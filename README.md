# dynamic_gaussian_splatting

Train dynamic scene reconstruction: 

```
python simple_trainer.py default --data_dir data/hypernerf/virg/vrig-chicken/ --result_dir results/vrig-chicken
```

```
python simple_trainer.py default --data_dir /cluster/scratch/smorkva/tf_test_bag --result_dir results/tf_test_bag
```

View reconstructed dynamic scene:

```
python simple_viewer.py --ckpt results/vrig-chicken/ckpts/ckpt_29999_rank0.pt 
```
