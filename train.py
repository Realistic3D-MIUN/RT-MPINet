import parameters as params
from model import *
from dataloader import *
import torch
import numpy as np
import os
import time
import helperFunctions as helper
from loss import MS_SSIM_L1_LOSS, FocalFrequencyLoss as FFL, SILogLoss, GradL1Loss
from utils.utils import (
    image_to_tensor,
    disparity_to_tensor,
    render_3dphoto,
    render_novel_view,
)

# we train with multiple resolutions, to reduce scale ambugity
train_dataloader_256 = LFDataLoader(params.TRAIN_LOCATION, height = 256, width = 256)
train_dataloader_384 = LFDataLoader(params.TRAIN_LOCATION, height = 384, width = 384)
train_dataloader_512 = LFDataLoader(params.TRAIN_LOCATION, height = 256, width = 384) # if you have more VRAM, put this to 512x512, for this example I have put this 256x384, even though the train_dataloader_512 might suggest its for 512x512

train_loader_256 = DataLoader(train_dataloader_256, batch_size=params.BATCH_SIZE, shuffle=True,num_workers=2)
print("Total Train Batches: ", len(train_loader_256))

train_loader_384 = DataLoader(train_dataloader_384, batch_size=params.BATCH_SIZE, shuffle=True,num_workers=2)
print("Total Train Batches: ", len(train_loader_384))

train_loader_512 = DataLoader(train_dataloader_512, batch_size=params.BATCH_SIZE, shuffle=True,num_workers=2)
print("Total Train Batches: ", len(train_loader_512))


torch.manual_seed(1997)
model = MMPI(total_image_input=params.params_number_input)

if params.START_EPOCH != 0:
    model = helper.load_Checkpoint(params.RESUME_CHECKPOINT_LOCATION, model)
    print("Resuming training from: ",params.RESUME_CHECKPOINT_LOCATION)
else:
    model = helper.load_Checkpoint(params.START_CHECKPOINT_LOCATION, model)

model = nn.DataParallel(model)
model.module.feature_encoder.FeatureEncoder.requires_grad_(False)
model.to(params.DEVICE)

params_to_optimizer = [
    {'params': model.parameters()}
]
optimizer = torch.optim.AdamW(params_to_optimizer, lr=params.LEARNING_RATE)
#optimizer = torch.optim.Adam(params_to_optimizer, lr=params.LEARNING_RATE)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=params.T_max, eta_min=0.0000001)

L1 = nn.SmoothL1Loss()
L2 = nn.MSELoss()
criterion = MS_SSIM_L1_LOSS()
ffl = FFL(loss_weight=1.0,alpha=1.0)

Depth_L1 = GradL1Loss()
Depth_L2 = nn.MSELoss()
Depth_SI = SILogLoss()

def train(model, epochs = 1, start_epoch = 0):
    iteration = []
    training_loss_list = [np.Inf]
    training_log = []
    model.train()
    iteration = 0
    print("Status: Starting Training")
    prev_loss = np.Inf
    start_time = time.time()

    #torch.autograd.set_detect_anomaly(True)
    for i in range(start_epoch, epochs):
        print('Epoch:', (i+1), 'LR:', scheduler.get_lr())
        print("\n")
        for x_256, x_384, x_512 in zip(train_loader_256, train_loader_384, train_loader_512):
            x_List = [x_256,x_384,x_512]
            for x_idx in range(3):
                batch_height = 256
                batch_width = 384
                if x_idx == 0:
                    batch_height = 256
                    batch_width = 256
                elif x_idx == 1:
                    batch_height = 384
                    batch_width = 384

                #print(batch_height, batch_width)
                x = x_List[x_idx]
                iteration += 1
                #================== R Image Pass ======================#
                img_input = x['img_input'].to(params.DEVICE)
                grid = x['grid'].to(params.DEVICE)
                k_src_inv = x['k_src_inv'].to(params.DEVICE)
                k_tgt = x['k_tgt'].to(params.DEVICE)
                pose = x['pose'].to(params.DEVICE)
                target_image = x['img_target'].to(params.DEVICE)
                target_depth = x['depth_target'].to(params.DEVICE)
                homography_sampler = HomographySample(batch_height, batch_width, params.DEVICE)                                    
                merged_feature_rgb, merged_feature_sigma, recon_depth = model(img_input, batch_height, batch_width)
                recon_img = render_novel_view(merged_feature_rgb,
                                        merged_feature_sigma,
                                        grid,
                                        pose,
                                        k_src_inv,
                                        k_tgt,
                                        homography_sampler)

                image_loss1 = L1(recon_img, target_image)
                image_loss2 = L2(recon_img, target_image)
                mssim = criterion(recon_img, target_image)
                fl_loss = ffl(recon_img, target_image)
                #loss = loss1+loss2+fl_loss+mssim
                image_loss = image_loss2+image_loss1+mssim+fl_loss

                depth_loss1 = Depth_L1(recon_depth, target_depth)
                depth_loss2 = Depth_L2(recon_depth, target_depth)
                depth_loss3 = Depth_SI(recon_depth, target_depth)
                depth_loss = depth_loss1+depth_loss2+depth_loss3

                loss = depth_loss+image_loss

                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()


                image_l1_loss = image_loss1.item()
                image_l2_loss = image_loss2.item()
                image_mix_loss = loss.item()

                depth_l1_loss = depth_loss1.item()
                depth_l2_loss = depth_loss2.item()
                depth_mix_loss = depth_loss.item()

                mix_loss = loss.item()

                #================== Print Information for Loss ======================#
                if iteration % 2 == 0:
                    print('Epoch: {}\tIteration: {},\tRGB L1: {:.7f},\tRGB L2: {:.7f},\tRGB Mix: {:.7f},\tDepth L1: {:.7f},\tDepth L2: {:.7f},\tDepth Mix: {:.7f},\tDepth+RGB Mix: {:.7f}'.format((i + 1),
                                                                iteration,
                                                                image_l1_loss,
                                                                image_l2_loss,
                                                                image_mix_loss,
                                                                depth_l1_loss,
                                                                depth_l2_loss,
                                                                depth_mix_loss,
                                                                mix_loss),end="\r")

                if iteration % params.PRINT_INTERVAL == 0:
                    print_string = 'Epoch: {}\tIteration: {},\tRGB L1: {:.7f},\tRGB L2: {:.7f},\tRGB Mix: {:.7f},\tDepth L1: {:.7f},\tDepth L2: {:.7f},\tDepth Mix: {:.7f},\tDepth+RGB Mix: {:.7f}'.format((i + 1),
                                                                iteration,
                                                                image_l1_loss,
                                                                image_l2_loss,
                                                                image_mix_loss,
                                                                depth_l1_loss,
                                                                depth_l2_loss,
                                                                depth_mix_loss,
                                                                mix_loss)
                    print(print_string,end="\r")
                    training_loss_list.append(mix_loss)
                    training_log.append(print_string)
                    helper.writeLog(training_log, params.LOG_FILE_LOCATION)
                    model.train()

        print("\n")
        print("Epoch {}\tTime: {:.7f} mins".format((i+1),(time.time()-start_time)/60))
        print("\n")
        if(prev_loss > training_loss_list[-1]):
            prev_loss = training_loss_list[-1]
            helper.save_checkpoint(model, params.CHECKPOINT_LOCATION+"checkpoint_best.pth")
            helper.save_checkpoint(model, params.CHECKPOINT_LOCATION + "checkpoint_" + str(i + 1) + '.pth')
        scheduler.step()

train(model, params.NUM_EPOCHS, params.START_EPOCH)
