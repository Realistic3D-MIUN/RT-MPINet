import os
import random
import numpy as np
import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torch.utils.data.dataset import Dataset
from PIL import Image
import torch.nn.functional as F
import parameters as params
from utils.mpi.homography_sampler import HomographySample

class LFDataLoader(Dataset):
    def __init__(self, filename,height=512,width=512):
        self.filename = filename
        lists_and_labels = np.loadtxt(filename, dtype=str)
        random.shuffle(lists_and_labels)
        self._input_rgb = lists_and_labels[:, 0] # this will read all input RGB images path
        self._output_rgb = lists_and_labels[:, 4] # this will read all output RGB image path
        self._output_x = lists_and_labels[:, 5] # target x translation
        self._output_y = lists_and_labels[:, 6] # target y translation
        self._output_z = lists_and_labels[:, 7] # target z translation
        self.height = height
        self.width = width
        
        self.__length = len(self._input_rgb)

    def get_transformer(self):
        transform = transforms.Compose([transforms.Resize((self.height, self.width)),
                                        transforms.ToTensor()])
        return transform

    def __len__(self):
        return self.__length

    def getPositionVector(self,x,y,z): # not required, this is part of other dataloader, feel free to remove it
        vector = torch.zeros((1,3),dtype=torch.float)
        normalized_x = (float(format(x,'.7f')) - (-0.1)) / (0.1 - (-0.1))
        normalized_y = (float(format(y,'.7f')) - (-0.1)) / (0.1 - (-0.1))
        normalized_z = (float(format(z,'.7f')) - (-0.1)) / (0.1 - (-0.1))
        vector[0][0] = normalized_x
        vector[0][1] = normalized_y
        vector[0][2] = normalized_z
        return vector

    def __getitem__(self, index):
        transform = self.get_transformer()

        source_path = self._input_rgb[index]
        img_input = Image.open(source_path).convert('RGB')
        img_input = transform(img_input)

        x_t = float(self._output_x[index])
        y_t = float(self._output_y[index])
        z_t = float(self._output_z[index])
        
        target_path = self._output_rgb[index]
        img_target = Image.open(target_path).convert('RGB')
        img_target = transform(img_target)


        grid = params.get_disparity_all_src()
        k_tgt = torch.tensor([[0.58, 0, 0.5],[0, 0.58, 0.5],[0, 0, 1]]) #unit assumption, we aren't doing super large baseline where exact cam params will be required
        k_tgt[0, :] *= self.height
        k_tgt[1, :] *= self.width
        k_src_inv = torch.inverse(k_tgt)

        pose = torch.eye(4)
        pose[0,3] = x_t
        pose[1,3] = y_t
        pose[2,3] = z_t

        depth_path = self._input_rgb[index]
        depth_path = depth_path.replace("/source/","/source_depth/") # the source images are saved in 'source' directory, and I have saved the corresponding depths to 'source_depth' folder, so I can just replace part of rgb image path and read depth
        depth_path = depth_path.replace(".png","_depth.pt") #the depth tensor is saved as .pt
        depth = torch.load(depth_path)
        depth = F.interpolate(depth[None], (self.height, self.width), mode='bilinear', align_corners=False)[0, 0]
        depth_target = depth.unsqueeze(0)

        input_dict = {'img_input': img_input,
                      'grid':grid,
                      'k_src_inv':k_src_inv,
                      'k_tgt':k_tgt,
                      'pose':pose,
                      'img_target': img_target,
                      'depth_target': depth_target}
        return input_dict
