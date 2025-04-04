# dynamic_gaussian_splatting

Train dynamic scene reconstruction: 

```
python simple_trainer.py mcmc --data_dir experiments/gauss_flow/data/hypernerf/vrig-chicken/ --result_dir experiments/gauss_flow/results/vrig-chicken
```

View reconstructed dynamic scene:

```
python simple_viewer.py --ckpt experiments/gauss_flow/results/vrig-chicken/ckpts/ckpt_14999_rank0.pt 
```
