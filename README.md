<div align="center">
  <a href="https://miun.diva-portal.org/smash/record.jsf?pid=diva2%3A1989561"><img src='https://img.shields.io/badge/-Paper-00629B?style=flat&logo=ieee&logoColor=white' alt='arXiv'></a>
  <a href='https://realistic3d-miun.github.io/Research/RT_MPINet/index.html'><img src='https://img.shields.io/badge/Project_Page-Website-green?logo=googlechrome&logoColor=white' alt='Project Page'></a>
  <a href='https://huggingface.co/spaces/3ZadeSSG/RT-MPINet'><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Demo_(RT_MPINet)-blue'></a>
</div>

# RT-MPINet
#### Real-Time View Synthesis with Multiplane Image Network using Multimodal Supervision (RT-MPINet)

For basic setup, head to our [main](https://github.com/Realistic3D-MIUN/RT-MPINet/tree/main) branch. This training branch only covers the core training functions.


## Dummy Data
Its as follows, the lf_train.txt has multiple lines, where each line is:-

```<input_image_path> <input_image_x> <input_image_y> <input_image_z> <input_image_path> <output_image_x> <output_image_y> <output_image_z>```

* Right now, there are some random images in `dummy_data` folder. For training the input_image x,y,z is expected to be 0,0,0 (as you can see from dataloader, we do not read the input image pose)
* You can use any large foundation model to generate your own traininig data, but is not recommended anymore as to outperform this model, you need significant data, and using dynamic pair creatioon makes more sense rather than pre-processing and saving it on disk. (Unless you got large storage capacity)

### Actual Logs
Check Logs directory to see how the log flie might look like when training the model

### Quick Run

1. Copy the model definition into model.py (right now I have used the model_Medium's definition)
2. Run  `createBlankModel.py` to create an initial checkpoint
3. Rum  `train.py` and you will be able to see the training logs

### About Training File
1. Uses multi-resolution training (256x256, 256x384, 384x384)
2. Can use multi-gpu training via data parallel as the homography has been moved to training loop
3. Uses scheduler to clamp lr dynamically
4. Setting START_EPOCH to your last epoch can allow to resume training.


## Citation
If you use our work please use following citation:
```
@inproceedings{gond2025rtmpi,
  title={Real-Time View Synthesis with Multiplane Image Network using Multimodal Supervision},
  author={Gond, Manu and Shamshirgarha, Mohammadreza and Zerman, Emin and Knorr, Sebastian and Sj{\"o}str{\"o}m, M{\aa}rten},
  booktitle={2025 IEEE 27th International Workshop on Multimedia Signal Processing (MMSP)},
  pages={},
  year={2025},
  organization={IEEE}
}
```

