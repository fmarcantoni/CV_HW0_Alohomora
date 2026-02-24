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

import cv2
import os
import sys
import glob
import random
from skimage import data, exposure, img_as_float
import matplotlib.pyplot as plt
import numpy as np
import time
from torchvision.transforms import ToTensor
from torchvision import datasets, transforms
import torchvision
import argparse
import shutil
import string
import math as m
from sklearn.metrics import confusion_matrix
from torchvision.datasets import CIFAR10
#from tqdm.notebook import tqdm
from tqdm import tqdm
import torch
from Network.Network import CIFAR10Model, ImprovedCIFAR10Model, DenseNetCIFAR, ResNet18, ResNeXt18
from Misc.MiscUtils import *
from Misc.DataUtils import *
#import seaborn as sns

# Don't generate pyc codes
sys.dont_write_bytecode = True

def SetupAll():
    """
    Outputs:
    ImageSize - Size of the Image
    """   
    # Image Input Shape
    ImageSize = [32, 32, 3]

    return ImageSize

def StandardizeInputs(Img):
    ##########################################################################
    # Add any standardization or cropping/resizing if used in Training here!
    ##########################################################################
    return Img

    
def ReadImages(Img):
    """
    Outputs:
    I1Combined - I1 image after any standardization and/or cropping/resizing to ImageSize
    I1 - Original I1 image for visualization purposes only
    """    
    I1 = Img
    
    if(I1 is None):
        # OpenCV returns empty list if image is not read! 
        print('ERROR: Image I1 cannot be read')
        sys.exit()
        
    I1S = StandardizeInputs(np.float32(I1))

    I1Combined = np.expand_dims(I1S, axis=0)

    return I1Combined, I1
                

def Accuracy(Pred, GT):
    """
    Inputs: 
    Pred are the predicted labels
    GT are the ground truth labels
    Outputs:
    Accuracy in percentage
    """
    return (np.sum(np.array(Pred)==np.array(GT))*100.0/len(Pred))

def ReadLabels(LabelsPathTest, LabelsPathPred):
    if(not (os.path.isfile(LabelsPathTest))):
        print('ERROR: Test Labels do not exist in '+LabelsPathTest)
        sys.exit()
    else:
        LabelTest = open(LabelsPathTest, 'r')
        LabelTest = LabelTest.read()
        LabelTest = map(float, LabelTest.split())

    if(not (os.path.isfile(LabelsPathPred))):
        print('ERROR: Pred Labels do not exist in '+LabelsPathPred)
        sys.exit()
    else:
        LabelPred = open(LabelsPathPred, 'r')
        LabelPred = LabelPred.read()
        LabelPred = map(float, LabelPred.split())
        
    return LabelTest, LabelPred

def PlotAccuracy(test_accuracies, save_dir):
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(test_accuracies) + 1), test_accuracies, marker='o', color='b', linestyle='-')
    plt.title('Test Accuracy Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.grid(True)
    plt.savefig(save_dir)
    print(f"Accuracy plot saved to {save_dir}")
    plt.show()

def ConfusionMatrix(LabelsTrue, LabelsPred, model_architecture, save_path=None):
    """
    LabelsTrue - True labels
    LabelsPred - Predicted labels
    """
    title = ''
    if model_architecture == 'basic':
        title = 'CIFAR-10'
    elif model_architecture == 'improved':
        title = 'Improved CIFAR-10'
    elif model_architecture == 'resnet':
        title = 'ResNet'
    elif model_architecture == 'resnext':
        title = 'ResNeXt'
    elif model_architecture == 'densenet':
        title = 'DenseNet'
    else:
        # Raising a formal error to stop execution
        raise ValueError(
            f"Invalid architecture: '{model_architecture}'. "
            "Must be one of: basic, improved, resnet, resnext, densenet."
        )

    # Get the confusion matrix using sklearn.
    LabelsTrue, LabelsPred = list(LabelsTrue), list(LabelsPred)
    cm = confusion_matrix(y_true=LabelsTrue,  # True class for test-set.
                          y_pred=LabelsPred)  # Predicted class.

    # Print the confusion matrix as text.
    for i in range(10):
        print(str(cm[i, :]) + ' ({0})'.format(i))

    # Print the class-numbers for easy reference.
    class_numbers = [" ({0})".format(i) for i in range(10)]
    print("".join(class_numbers))

    print('Accuracy: '+ str(Accuracy(LabelsPred, LabelsTrue)), '%')

    ## Show and Save Confusion Matrix
    plt.figure(figsize=(8, 8))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(f"{title} Confusion Matrix")
    plt.colorbar()

    classes = list(range(10))
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes)
    plt.yticks(tick_marks, classes)

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path)
        print(f"Confusion matrix saved to {save_path}")
    plt.show()


def TestOperation(ImageSize, ModelPath, ModelArchitecture, TestSet, LabelsPathPred):
    """
    Inputs: 
    ImageSize is the size of the image
    ModelPath - Path to load trained model from
    ModelArchitecture - the type of architecture: basic, improved, resnet, resnext, densenet.
    TestSet - The test dataset
    LabelsPathPred - Path to save predictions
    Outputs:
    Predictions written to /content/data/TxtFiles/PredOut.txt
    """

    # Use 'mps' for Mac GPU acceleration, otherwise 'cpu'
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    #ResultsDir = '/Users/pippo/Desktop/Computer Vision/fmarcantoni_hw0/Phase2/results'
    ResultsDir = './results_ResNeXt18'
    os.makedirs(ResultsDir, exist_ok=True)
    LabelsPathPred = os.path.join(ResultsDir, 'PredOut.txt')

    all_preds = []
    all_gt = []
    
    ### Initialize Model
    if ModelArchitecture == 'basic':
        model = CIFAR10Model(InputSize=3, OutputSize=10)
    elif ModelArchitecture == 'improved':
        model = ImprovedCIFAR10Model(InputSize=3, OutputSize=10)
    elif ModelArchitecture == 'resnet':
        model = ResNet18()
    elif ModelArchitecture == 'resnext':
        model = ResNeXt18()
    elif ModelArchitecture == 'densenet':
        model = DenseNetCIFAR.create_densenet40()
    else:
        # Raising a formal error to stop execution
        raise ValueError(
            f"Invalid architecture: '{ModelArchitecture}'. "
            "Must be one of: basic, improved, resnet, resnext, densenet."
        )
    
    CheckPoint = torch.load(ModelPath)
    model.load_state_dict(CheckPoint['model_state_dict'])
    model.to(device)
    model.eval()

    print('Number of parameters in this model are %d ' % len(model.state_dict().items()))
    # for name, param in model.named_parameters():
    #     if param.requires_grad:
    #         print ("Name: "+ name + ",  Data: " + param.data)

    OutSaveT = open(LabelsPathPred, 'w')
    for count in tqdm(range(len(TestSet)), desc="Testing", leave=False): 
        Img, Label = TestSet[count]
        # Ensure image is a tensor and on the correct device
        if not isinstance(Img, torch.Tensor):
            transform = transforms.ToTensor()
            Img = transform(Img)
        
        # Normalization as in training
        Img = Img * 2.0 - 1.0
            
        Img = Img.unsqueeze(0).to(device)
        
        with torch.no_grad():
            outputs = model(Img)
            PredT = torch.argmax(outputs).item()

        all_preds.append(PredT)
        all_gt.append(Label)
        OutSaveT.write(str(PredT)+'\n')
        
    OutSaveT.close()
    
    # Calculate Accuracy
    accuracy = (np.sum(np.array(all_preds) == np.array(all_gt)) * 100.0 / len(all_gt))
    return all_gt, all_preds, accuracy


       
def main():
    """
    Inputs: 
    None
    Outputs:
    Prints out the confusion matrix with accuracy
    """
    model_architecture = 'resnext'
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ResultsDir = '/Users/pippo/Desktop/Computer Vision/fmarcantoni_hw0/Phase2/Code/results_ResNeXt18'
    CheckpointsDir = '/Users/pippo/Desktop/Computer Vision/fmarcantoni_hw0/Phase2/Code/Checkpoints/'
    DataPath = '/Users/pippo/Desktop/Computer Vision/fmarcantoni_hw0/Phase2/CIFAR10/Test'
    os.makedirs(ResultsDir, exist_ok=True)

    # Parse Command Line arguments
    Parser = argparse.ArgumentParser()
    Parser.add_argument('--ModelPath', dest='ModelPath', default='/Users/pippo/Desktop/Computer Vision/fmarcantoni_hw0/Phase2/Code/Checkpoints/19model.ckpt', help='Path to load latest model from, Default:ModelPath')
    Parser.add_argument('--DataPath', dest='DataPath', default=DataPath, help='Path of labels file, Default:./TxtFiles/LabelsTest.txt')
    Args = Parser.parse_args()
    ModelPath = Args.ModelPath
    DataPath = Args.DataPath

    # --- Load Data ---
    # Using torchvision to get the whole test dataset
    # TrainSet = CIFAR10(root=DataPath, train=True, download=True, transform=transforms.ToTensor())
    # TestSet = CIFAR10(root=DataPath, train=False, download=True, transform=transforms.ToTensor())

    TrainSet = CIFAR10(root=DataPath, train=True, download=True, transform=torchvision.transforms.Compose([
                                        torchvision.transforms.RandomHorizontalFlip(),
                                        torchvision.transforms.RandomCrop(32, padding=4),
                                        torchvision.transforms.ToTensor()])
    )
    TestSet = CIFAR10(root=DataPath, train=False, download=True, transform=torchvision.transforms.Compose([
                                        torchvision.transforms.RandomHorizontalFlip(),
                                        torchvision.transforms.RandomCrop(32, padding=4),
                                        torchvision.transforms.ToTensor()])
    )

    
    
    # --- Model Initialization & Parameter Count ---
    ### Initialize Model
    if model_architecture == 'basic':
        model = CIFAR10Model(InputSize=3, OutputSize=10)
    elif model_architecture == 'improved':
        model = ImprovedCIFAR10Model(InputSize=3, OutputSize=10)
    elif model_architecture == 'resnet':
        model = ResNet18()
    elif model_architecture == 'resnext':
        model = ResNeXt18()
    elif model_architecture == 'densenet':
        model = DenseNetCIFAR.create_densenet40()
    else:
        # Raising a formal error to stop execution
        raise ValueError(
            f"Invalid architecture: '{model_architecture}'. "
            "Must be one of: basic, improved, resnet, resnext, densenet."
        )
    
    ImageSize = SetupAll()

    # --- Loop Over Saved Epochs ---

    num_epochs = 20 # Adjust this to your actual number of saved models
    
    train_accuracy_history = []
    test_accuracy_history = []

    final_train_gt, final_train_preds = [], []
    final_test_gt, final_test_preds = [], []

    print(f"Starting evaluation on {device}...")

    for epoch in range(num_epochs):
        ckpt_path = os.path.join(CheckpointsDir, f"{epoch}model.ckpt")
        
        if os.path.exists(ckpt_path):
            checkpoint = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            
            # ---- TRAIN SET ----
            train_gt, train_preds, train_acc = TestOperation(ImageSize, ckpt_path, model_architecture, TrainSet, ResultsDir)
            train_accuracy_history.append(train_acc)

            # ---- TEST SET ----
            test_gt, test_preds, test_acc = TestOperation(ImageSize, ckpt_path, model_architecture, TestSet, ResultsDir)
            test_accuracy_history.append(test_acc)

            final_train_gt, final_train_preds = train_gt, train_preds
            final_test_gt, final_test_preds = test_gt, test_preds

            print(f"Epoch {epoch}: Train Acc = {train_acc:.2f}% | Test Acc = {test_acc:.2f}%")

        else:
            print(f"Skipping: {ckpt_path} not found.")

    # ---- Accuracy Plot ----
    PlotAccuracy(
        train_accuracy_history,
        os.path.join(ResultsDir, 'train_accuracy.png')
    )
    
    PlotAccuracy(
        test_accuracy_history,
        os.path.join(ResultsDir, 'test_accuracy.png')
    )

    # ---- Confusion Matrices (Last Epoch) ----
    ConfusionMatrix(
        final_train_gt,
        final_train_preds,
        model_architecture,
        save_path=os.path.join(ResultsDir, 'train_confusion_matrix.png')
    )

    ConfusionMatrix(
        final_test_gt,
        final_test_preds,
        model_architecture,
        save_path=os.path.join(ResultsDir, 'test_confusion_matrix.png')
    )

if __name__ == '__main__':
    main()