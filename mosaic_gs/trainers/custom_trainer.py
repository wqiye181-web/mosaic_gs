from __future__ import annotations

import csv
from datetime import datetime
import functools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Type, cast

from rich import box, style
from rich.panel import Panel
from rich.table import Table

from nerfstudio.engine.trainer import Trainer, TrainerConfig, TRAIN_INTERATION_OUTPUT
from nerfstudio.engine.callbacks import TrainingCallbackLocation
from nerfstudio.utils import profiler, writer
from nerfstudio.utils.writer import EventName
from nerfstudio.utils.rich_utils import CONSOLE

import torch

time_breakdown_file = 'time_breakdown.csv'

@dataclass
class CustomTrainerConfig(TrainerConfig):
    """Configuration for training regimen"""

    _target: Type = field(default_factory=lambda: CustomTrainer)

    is_debug_mode: bool = False
    steps_per_debug_iter: int = 20


class CustomTrainer(Trainer):
    """Trainer class

    Args:
        config: The configuration object.
        local_rank: Local rank of the process.
        world_size: World size of the process.

    Attributes:
        config: The configuration object.
        local_rank: Local rank of the process.
        world_size: World size of the process.
        device: The device to run the training on.
        pipeline: The pipeline object.
        optimizers: The optimizers object.
        callbacks: The callbacks object.
        training_state: Current model training state.
    """


    def _after_train(self) -> None:
        """Function to run after training is complete"""
        self.training_state = "completed"  # used to update the webui state
        # save checkpoint at the end of training
        self.save_checkpoint(self.step)
        
        dataset_name = self.config.data.parent.name
        scene_name = self.config.data.name
        date = datetime.now().strftime("%Y-%m-%d")

        scene_images_path = Path("results") / dataset_name / "images" / scene_name / self.config.experiment_name / f"{self.config.method_name}_{date}"
        scene_images_path.mkdir(parents=True, exist_ok=True)

        segmentation_path = Path(f"{scene_images_path}_segmentation")
        segmentation_path.mkdir(parents=True, exist_ok=True)

        edit_path = Path(f"{scene_images_path}_edit")
        edit_path.mkdir(parents=True, exist_ok=True)

        covisible_path = self.config.data / "covisible" / "2x" / "val"
        metrics_dict = self.pipeline.get_average_eval_image_metrics(
            step=self.step, 
            path_by_output_name={"rendered_img": scene_images_path, "segmentation": segmentation_path, "edit_img": edit_path}, 
            get_std=False
        )

        # self.pipeline.save_train_frame_renders(output_path=scene_images_path)
        self._save_metrics_to_csv(metrics_dict)
        
        # write out any remaining events (e.g., total train time)
        writer.write_out_storage()
        table = Table(
            title=None,
            show_header=False,
            box=box.MINIMAL,
            title_style=style.Style(bold=True),
        )
        table.add_row("Config File", str(self.config.get_base_dir() / "config.yml"))
        table.add_row("Checkpoint Directory", str(self.checkpoint_dir))
        CONSOLE.print(Panel(table, title="[bold][green]:tada: Training Finished :tada:[/bold]", expand=False))

        # after train end callbacks
        for callback in self.callbacks:
            callback.run_callback_at_location(step=self.step, location=TrainingCallbackLocation.AFTER_TRAIN)

        if not self.config.viewer.quit_on_train_completion:
            self._train_complete_viewer()

    def _save_metrics_to_csv(self, metrics_dict: Dict):
        dataset_name = self.config.data.parent.name
        scene_name = self.config.data.name
        date = datetime.now().strftime("%Y-%m-%d")

        experiment_name = self.config.experiment_name
        if experiment_name == scene_name:
            experiment_name = "results"
        file_path = Path("results") / dataset_name / f"{self.config.method_name}_{date}" / f"{experiment_name}.csv"
        csv_dict = ["scene_name", "psnr", "lpips", "num_points", "d_num_points", "fps", "train_time", "ssim", "config_path"]

        csv_file_exists = file_path.exists()
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, mode="a", newline='') as file:
            csv_writer = csv.writer(file)
            if not csv_file_exists:
                csv_writer.writerow(csv_dict)

            num_static_points = metrics_dict.get("num_points", 0)
            num_dynamic_points = metrics_dict.get("d_num_points", num_static_points)
            train_time = 0
            for event in writer.EVENT_STORAGE:
                event_name = event.get("name", "")
                if event_name == EventName.TOTAL_TRAIN_TIME.value:
                    train_time = event.get("event", 0) / 60
                    break

            csv_writer.writerow([
                scene_name,
                f"{metrics_dict['psnr']:.3f}",
                f"{metrics_dict['lpips']:.3f}",
                num_static_points,
                num_dynamic_points,
                f"{metrics_dict['fps']:.3f}",
                f"{train_time:.3f}",
                f"{metrics_dict['ssim']:.3f}",
                str(self.config.get_base_dir() / "config.yml")
            ])
            with open(time_breakdown_file, 'a', newline='') as csvfile:
                csv_writer = csv.writer(csvfile)
                csv_writer.writerow([scene_name, 'Entire Training', f"{(train_time * 60):.3f}"])
            

    @profiler.time_function
    def _experimental_train_iteration(self, step: int) -> TRAIN_INTERATION_OUTPUT:
        """Run one iteration with a batch of inputs. Returns dictionary of model losses.

        Args:
            step: Current training step.
        """

        needs_zero = [
            group for group in self.optimizers.parameters.keys() if step % self.gradient_accumulation_steps[group] == 0
        ]
        self.optimizers.zero_grad_some(needs_zero)
        cpu_or_cuda_str: str = self.device.split(":")[0]
        cpu_or_cuda_str = "cpu" if cpu_or_cuda_str == "mps" else cpu_or_cuda_str

        with torch.autocast(device_type=cpu_or_cuda_str, enabled=self.mixed_precision):
            _, loss_dict, metrics_dict = self.pipeline.get_train_loss_dict(step=step)
            loss = functools.reduce(torch.add, loss_dict.values())

        is_debug_step = self.config.is_debug_mode and step % self.config.steps_per_debug_iter == 0
        if is_debug_step:
            grads_per_loss = {}
            model_params = {name: par for name, par in self.pipeline.model.named_parameters() if par.requires_grad}
            for tag, loss_term in loss_dict.items():
                grads = torch.autograd.grad(
                    self.grad_scaler.scale(loss_term),
                    list(model_params.values()), 
                    retain_graph=True, 
                    allow_unused=True,
                )
                grads_per_loss[tag] = {par_name: grads for par_name, grads in zip(model_params.keys(), grads)}
            self.pipeline.model.set_grads_per_loss(grads_per_loss)
            
        self.grad_scaler.scale(loss).backward()  # type: ignore
        
        needs_step = [
            group
            for group in self.optimizers.parameters.keys()
            if step % self.gradient_accumulation_steps[group] == self.gradient_accumulation_steps[group] - 1
        ]
        self.optimizers.optimizer_scaler_step_some(self.grad_scaler, needs_step)

        if self.config.log_gradients:
            total_grad = 0
            for tag, value in self.pipeline.model.named_parameters():
                assert tag != "Total"
                if value.grad is not None:
                    grad = value.grad.norm()
                    metrics_dict[f"Gradients/{tag}"] = grad  # type: ignore
                    total_grad += grad

            metrics_dict["Gradients/Total"] = cast(torch.Tensor, total_grad)  # type: ignore

        scale = self.grad_scaler.get_scale()
        self.grad_scaler.update()
        # If the gradient scaler is decreased, no optimization step is performed so we should not step the scheduler.
        if scale <= self.grad_scaler.get_scale():
            self.optimizers.scheduler_step_all(step)

        # Merging loss and metrics dict into a single output.
        return loss, loss_dict, metrics_dict  # type: ignore
