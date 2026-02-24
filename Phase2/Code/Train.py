#!/usr/bin/env python3

"""
RBE/CS549 Spring 2022: Computer Vision
Homework 0: Alohomora: Phase 2 Starter Code

Colab file can be found at:
    https://colab.research.google.com/drive/1FUByhYCYAfpl8J9VxMQ1DcfITpY8qgsF

Author(s): 
Prof. Nitin J. Sanket (nsanket@wpi.edu), Lening Li (lli4@wpi.edu), Gejji, Vaishnavi Vivek (vgejji@wpi.edu)
Robotics Engineering Department,
Worcester Polytechnic Institute

Code adapted from CMSC733 at the University of Maryland, College Park.
"""

# Dependencies:
# opencv, do (pip install opencv-python)
# skimage, do (apt install python-skimage)
# termcolor, do (pip install termcolor)


import torch
import torch.nn as nn
import torchvision
from torch.utils.tensorboard import SummaryWriter
import torch.optim as optim
from torch.optim import AdamW
from torchvision.datasets import CIFAR10
import cv2
import sys
import os
import numpy as np
import random
import skimage
import PIL
import os
import glob
import random
from skimage import data, exposure, img_as_float
import matplotlib.pyplot as plt
import time
from torchvision import datasets, transforms
from torchvision.transforms import ToTensor
import argparse
import shutil
import string
from termcolor import colored, cprint
import math as m
#from tqdm.notebook import tqdm
from tqdm import tqdm
#import Misc.ImageUtils as iu
from Network.Network import CIFAR10Model, ImprovedCIFAR10Model, DenseNetCIFAR, ResNet18, ResNeXt18
from Misc.MiscUtils import *
from Misc.DataUtils import *



# Don't generate pyc codes
sys.dont_write_bytecode = True

    
def GenerateBatch(TrainSet, TrainLabels, ImageSize, MiniBatchSize):
    """
    Inputs: 
    TrainSet - Variable with Subfolder paths to train files
    NOTE that Train can be replaced by Val/Test for generating batch corresponding to validation (held-out testing in this case)/testing
    TrainLabels - Labels corresponding to Train
    NOTE that TrainLabels can be replaced by Val/TestLabels for generating batch corresponding to validation (held-out testing in this case)/testing
    ImageSize is the Size of the Image
    MiniBatchSize is the size of the MiniBatch
   
    Outputs:
    I1Batch - Batch of images
    LabelBatch - Batch of one-hot encoded labels 
    """
    I1Batch = []
    LabelBatch = []
    
    ImageNum = 0
    while ImageNum < MiniBatchSize:
        # Generate random image
        RandIdx = random.randint(0, len(TrainSet)-1)
        
        I1, Label = TrainSet[RandIdx]

        # Normalize to [-1, 1]
        I1 = I1 * 2.0 - 1.0

        # Append All Images and Mask
        I1Batch.append(I1)
        LabelBatch.append(torch.tensor(Label))
        ImageNum += 1
        
    return torch.stack(I1Batch), torch.stack(LabelBatch)


def PrettyPrint(NumEpochs, DivTrain, MiniBatchSize, NumTrainSamples, LatestFile):
    """
    Prints all stats with all arguments
    """
    print('Number of Epochs Training will run for ' + str(NumEpochs))
    print('Factor of reduction in training data is ' + str(DivTrain))
    print('Mini Batch Size ' + str(MiniBatchSize))
    print('Number of Training Images ' + str(NumTrainSamples))
    if LatestFile is not None:
        print('Loading latest checkpoint with the name ' + LatestFile)              

    

def TrainOperation(TrainLabels, NumTrainSamples, ImageSize,
                   NumEpochs, MiniBatchSize, SaveCheckPoint, CheckPointPath, ModelArchitecture,
                   DivTrain, LatestFile, TrainSet, LogsPath):
    """
    Inputs: 
    TrainLabels - Labels corresponding to Train/Test
    NumTrainSamples - length(Train)
    ImageSize - Size of the image
    NumEpochs - Number of passes through the Train data
    MiniBatchSize is the size of the MiniBatch
    SaveCheckPoint - Save checkpoint every SaveCheckPoint iteration in every epoch, checkpoint saved automatically after every epoch
    CheckPointPath - Path to save checkpoints/model
    DivTrain - Divide the data by this number for Epoch calculation, use if you have a lot of dataor for debugging code
    LatestFile - Latest checkpointfile to continue training
    TrainSet - The training dataset
    LogsPath - Path to save Tensorboard Logs
    Outputs:
    Saves Trained network in CheckPointPath and Logs to LogsPath
    """
    ###############################################
    # Define the results folder and create it if it doesn't exist
    PlotPath = "results_ResNeXt18"
    if not os.path.exists(PlotPath):
        os.makedirs(PlotPath)
        print(f"Created directory: {PlotPath}")

    # 1. MAC MEMORY & GPU OPTIMIZATION
    # Use 'mps' for Mac GPU acceleration, otherwise 'cpu'
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    ### Initialize Model
    if ModelArchitecture == 'basic':
        model = CIFAR10Model(InputSize=3, OutputSize=10)
    elif ModelArchitecture == 'improved':
        model = ImprovedCIFAR10Model(InputSize=3, OutputSize=10)
    elif ModelArchitecture == 'resnet':
        model = ResNet18()
    elif ModelArchitecture == 'resnext':
        model = ResNeXt18()
        #model = GenericResNet.create_resnext50(OutputSize=10)
    elif ModelArchitecture == 'densenet':
        model = DenseNetCIFAR.create_densenet40()
    else:
        # Raising a formal error to stop execution
        raise ValueError(
            f"Invalid architecture: '{ModelArchitecture}'. "
            "Must be one of: basic, improved, resnet, resnext, densenet."
        )
    
    print("Training " + ModelArchitecture + " architecture...")

    model.to(device)
    ###############################################
    
    # Optimizer 
    Optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)

    # Initialize scheduler for decaying learning rate
    Scheduler = torch.optim.lr_scheduler.StepLR(
        Optimizer, step_size=5, gamma=0.1
    )
    # Tensorboard
    # Create a summary to monitor loss tensor
    Writer = SummaryWriter(LogsPath)

    StartEpoch = 0
    if LatestFile is not None:
        CheckPoint = torch.load(CheckPointPath + LatestFile + '.ckpt')
        # Extract only numbers from the name
        StartEpoch = int(''.join(c for c in LatestFile.split('a')[0] if c.isdigit()))
        model.load_state_dict(CheckPoint['model_state_dict'])
        Optimizer.load_state_dict(CheckPoint['optimizer_state_dict'])
        StartEpoch = CheckPoint["epoch"] + 1
        #StartEpoch = CheckPoint.get("epoch", 0) + 1
        print('Loaded latest checkpoint with the name ' + LatestFile + '.... Resuming from epoch: ' + StartEpoch)
    
    loss_epochs = []
    accuracy_epochs = []

    bar = tqdm(range(StartEpoch, NumEpochs), desc="Training Progress")
        
    for Epochs in bar:
        model.train()
        epoch_outputs = []

        # Increase batch size as training progresses
        if Epochs == 10:
            MiniBatchSize *= 2
        if Epochs == 20:
            MiniBatchSize *= 2


        NumIterationsPerEpoch = int(NumTrainSamples/MiniBatchSize/DivTrain)
        for PerEpochCounter in range(NumIterationsPerEpoch):

            I1Batch, LabelBatch = GenerateBatch(TrainSet, TrainLabels, ImageSize, MiniBatchSize)
    
            # Combine back into the format your model expects
            Batch = (I1Batch.to(device), LabelBatch.to(device))

            # Backward
            Optimizer.zero_grad()
            LossThisBatch = model.training_step(Batch)
            LossThisBatch.backward()
            Optimizer.step()
            
            # Validation step
            with torch.no_grad():
                res = model.validation_step(Batch) # Use val_step to get loss/acc for plotting
                epoch_outputs.append(res)

    
        #result = model.validation_step(Batch)
        #global_step = Epochs*NumIterationsPerEpoch + PerEpochCounter
        #model.epoch_end(global_step, result)
        # Aggregate epoch metrics
        epoch_result = model.validation_epoch_end(epoch_outputs)
        model.epoch_end(Epochs, epoch_result)

        # Save metrics
        loss_epochs.append(epoch_result['loss'])
        accuracy_epochs.append(epoch_result['acc'])
        # loss_epochs.append(epoch_result['loss'].detach().cpu().item())
        # accuracy_epochs.append(epoch_result['acc'].detach().cpu().item())

        # TensorBoard logging
        # Writer.add_scalar('Loss/Epoch', epoch_result['loss'], Epochs)
        # Writer.add_scalar('Accuracy/Epoch', epoch_result['acc'], Epochs)
        # Writer.flush()

        # loss_epochs.append(result['loss'])
        # accuracy_epochs.append(result['acc'])
        # loss_epochs.append(result['loss'].detach().cpu().item())
        # accuracy_epochs.append(result['acc'].detach().cpu().item())

        # Save model every epoch
        SaveName = CheckPointPath + str(Epochs) + 'model.ckpt'
        torch.save({'epoch': Epochs,'model_state_dict': model.state_dict(),'optimizer_state_dict': Optimizer.state_dict(),'loss': LossThisBatch}, SaveName)
        print('\n' + SaveName + ' Model Saved...')
        print(f"\n--- Epoch {Epochs+1}/{NumEpochs} "
            f"Loss: {epoch_result['loss']:.4f}, "
            f"Acc: {epoch_result['acc']:.4f} ---")
        
        # Learning rate decay checking at every epoch
        Scheduler.step()


    # 5. Plotting
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(loss_epochs, label='Loss')
    plt.xlabel('Epochs'); plt.ylabel('Loss'); plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(accuracy_epochs, label='Accuracy')
    plt.xlabel('Epochs'); plt.ylabel('Accuracy'); plt.legend()
    
    plt.savefig(os.path.join(PlotPath, "training_metrics.png"))
    plt.show()
        

def main():
    """
    Inputs: 
    None
    Outputs:
    Runs the Training and testing code based on the Flag
    """
    # Parse Command Line arguments
    Parser = argparse.ArgumentParser()
    Parser.add_argument('--CheckPointPath', default='/Users/pippo/Desktop/Computer Vision/fmarcantoni_hw0/Phase2/Code/Checkpoints/', help='Path to save Checkpoints, Default: ../Checkpoints/')
    Parser.add_argument('--NumEpochs', type=int, default=50, help='Number of Epochs to Train for, Default:50')
    Parser.add_argument('--DivTrain', type=int, default=1, help='Factor to reduce Train data by per epoch, Default:1')
    Parser.add_argument('--MiniBatchSize', type=int, default=32, help='Size of the MiniBatch to use, Default:1')
    Parser.add_argument('--LoadCheckPoint', type=int, default=0, help='Load Model from latest Checkpoint from CheckPointsPath?, Default:0')
    Parser.add_argument('--LogsPath', default='Logs/', help='Path to save Logs for Tensorboard, Default=Logs/')
    
    ## Data Augmentation
    # TrainSet = torchvision.datasets.CIFAR10(root='./data', train=True,
    #     download=True, transform = transforms.ToTensor())

    TrainSet = torchvision.datasets.CIFAR10(root='./data', train=True,
        download=True, transform = torchvision.transforms.Compose([
                                        torchvision.transforms.RandomHorizontalFlip(),
                                        torchvision.transforms.RandomCrop(32, padding=4),
                                        torchvision.transforms.ToTensor()])
    )

    Args = Parser.parse_args()
    NumEpochs = Args.NumEpochs
    DivTrain = float(Args.DivTrain)
    MiniBatchSize = Args.MiniBatchSize
    LoadCheckPoint = Args.LoadCheckPoint
    CheckPointPath = Args.CheckPointPath
    LogsPath = Args.LogsPath

    BasePath = './data'
    ModelArchitecture = 'resnext'
    
    # Setup all needed parameters including file reading
    DirNamesTrain, SaveCheckPoint, ImageSize, NumTrainSamples, TrainLabels, NumClasses = SetupAll(BasePath, CheckPointPath)


    # Find Latest Checkpoint File
    if LoadCheckPoint==1:
        LatestFile = FindLatestModel(CheckPointPath)
    else:
        LatestFile = None
    
    # Pretty print stats
    PrettyPrint(NumEpochs, DivTrain, MiniBatchSize, NumTrainSamples, LatestFile)

    TrainOperation(TrainLabels, NumTrainSamples, ImageSize,
                NumEpochs, MiniBatchSize, SaveCheckPoint, CheckPointPath, ModelArchitecture,
                DivTrain, LatestFile, TrainSet, LogsPath)

    
if __name__ == '__main__':
    main()
 
