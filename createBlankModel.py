import torch
from model import *
import helperFunctions as helper
import parameters as params

torch.manual_seed(1997)
model = MMPI(total_image_input=params.params_number_input, height=384, width=384)
helper.save_checkpoint(model, "checkpoint/checkpoint_init.pth", save_parallel=False)



