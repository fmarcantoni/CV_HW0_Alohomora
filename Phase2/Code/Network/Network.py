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
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

def accuracy(outputs, labels):
    #_, preds = torch.max(outputs, dim=1)
    # Avoid calling GPU everytime
    #return torch.tensor(torch.sum(preds == labels).item() / len(preds))
    preds = outputs.argmax(dim=1)
    return (preds == labels).float().mean()

def loss_fn(out, labels):
    ###############################################
    loss = nn.CrossEntropyLoss()
    return loss(out, labels)

class ImageClassificationBase(nn.Module):
    def training_step(self, batch):
        images, labels = batch 
        out = self(images)                  # Generate predictions
        loss = loss_fn(out, labels) # Calculate loss
        return loss
    
    def validation_step(self, batch):
        images, labels = batch 
        out = self(images)                    # Generate predictions
        loss = loss_fn(out, labels)   # Calculate loss
        acc = accuracy(out, labels)           # Calculate accuracy
        return {'loss': loss.detach(), 'acc': acc}
        
    def validation_epoch_end(self, outputs):
        batch_losses = [x['loss'] for x in outputs]
        epoch_loss = torch.stack(batch_losses).mean()   # Combine losses
        batch_accs = [x['acc'] for x in outputs]
        epoch_acc = torch.stack(batch_accs).mean()      # Combine accuracies
        return {'loss': epoch_loss.item(), 'acc': epoch_acc.item()}
    
    def epoch_end(self, epoch, result):
        pass
        print("Epoch [{}], loss: {:.4f}, acc: {:.4f}".format(epoch, result['loss'], result['acc']))

###########################################################
# 1. FIRST NETWORK (CNN with 2 Layers)
###########################################################

class CIFAR10Model(ImageClassificationBase):
    def __init__(self, InputSize, OutputSize):
        """
        Inputs: 
        InputSize - Number of input channels (e.g., 3 for RGB)
        OutputSize - Number of output classes (e.g., 10 for CIFAR-10)
        """
        super().__init__() # Ensure the base class is initialized
        
        #############################
        # Network Initialization
        #############################
        # Feature Extraction (Convolutional Layers)
        self.conv1 = nn.Conv2d(InputSize, 16, kernel_size=5)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3)
        
        # Classifier (Fully Connected Layers)
        # Assuming input images are 32x32:
        # After Conv1 (5x5, no pad): 32 -> 28
        # After Conv2 (3x3, no pad): 28 -> 26
        # Flattened size: 32 filters * 26 * 26 = 21632
        self.fc1 = nn.Linear(32 * 26 * 26, 100)
        self.fc2 = nn.Linear(100, OutputSize)

    def forward(self, xb):
        """
        Input:
        xb is a MiniBatch of the current image [Batch, InputSize, H, W]
        Outputs:
        out - output of the network (logits)
        """
        #############################
        # Network Structure
        #############################
        # Conv Layer 1 + ReLU
        out = F.relu(self.conv1(xb))
        
        # Conv Layer 2 + ReLU
        out = F.relu(self.conv2(out))
        
        # Flatten for Dense Layers
        # .view() reshapes the tensor: -1 tells PyTorch to infer the size
        out = out.view(out.size(0), -1)
        
        # Fully Connected Layers
        out = F.relu(self.fc1(out))
        out = self.fc2(out) # Return raw logits
       
        return out
###########################################################
# 2. IMPROVED MODEL (CNN with BatchNorm and Dropout)
###########################################################

# Adds BatchNorm and MaxPool for better stability and feature reduction
class ImprovedCIFAR10Model(ImageClassificationBase):
    def __init__(self, InputSize, OutputSize):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(InputSize, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2), # 32x32 -> 16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2), # 16x16 -> 8x8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 256),
            nn.ReLU(),
            nn.Linear(256, OutputSize)
        )

    def forward(self, xb):
        return self.classifier(self.features(xb))
###########################################################
# 3. RESNET (Residual Network)
###########################################################

# class ResNetBlock(nn.Module):
#     def __init__(self, in_channels, out_channels, identity_downsample=None, stride=1):
#         super(ResNetBlock, self).__init__()
#         self.expansion = 2
#         self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
#         self.bn1 = nn.BatchNorm2d(out_channels)
#         self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1)
#         self.bn2 = nn.BatchNorm2d(out_channels)
#         self.conv3 = nn.Conv2d(out_channels, out_channels*self.expansion, kernel_size=1, stride=1, padding=0)
#         self.bn3 = nn.BatchNorm2d(out_channels*self.expansion)
#         self.relu = nn.ReLU()
#         self.identity_downsample = identity_downsample
        
#         # self.shortcut = nn.Sequential()
#         # if stride != 1 or in_channels != out_channels:
#         #     self.shortcut = nn.Sequential(
#         #         nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
#         #         nn.BatchNorm2d(out_channels)
#         #     )

#     def forward(self, x):
#         identity = x
#         x = self.conv1(x)
#         x = self.bn1(x)
#         x = self.relu(x)
#         x = self.conv2(x)
#         x = self.bn2(x)
#         x = self.relu(x)
#         x = self.conv3(x)
#         x = self.bn3(x)
#         x = self.relu(x)

#         if self.identity_downsample is not None:
#             identity = self.identity_downsample(identity)

#         x= x + identity
#         x = self.relu(x)
#         return x

#         # out = F.relu(self.bn1(self.conv1(x)))
#         # out = self.bn2(self.conv2(out))
#         # out += self.shortcut(x) # Residual connection [cite: 794]
#         # return F.relu(out)
    

# class ResNet(ImageClassificationBase): # ReNet50 --> [3, 4, 6, 3]
#     def __init__(self, block, layers, image_channels, num_classes):
#         super(ResNet, self).__init__()
#         self.in_channels = 64
#         self.conv1 = nn.Conv2d(image_channels, 64, kernel_size=7, stride=1, padding=1)
#         self.bn1 = nn.BatchNorm2d(64)
#         self.relu = nn.ReLU()
#         self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
#         #self.maxpool = nn.Identity()

#         # ResNet Layers
#         self.layer1 = self._make_layer(block, layers[0], out_channels=64, stride=1)
#         self.layer2 = self._make_layer(block, layers[1], out_channels=128, stride=2)
#         self.layer3 = self._make_layer(block, layers[2], out_channels=256, stride=2)
#         self.layer4 = self._make_layer(block, layers[3], out_channels=512, stride=2)

#         self.avgpool = nn.AdaptiveAvgPool2d((1,1))
#         self.fc = nn.Linear(512*2, num_classes)

#     def forward(self, x):
#         x = self.conv1(x)
#         x = self.bn1(x)
#         x = self.relu(x)
#         x = self.maxpool(x)

#         x = self.layer1(x)
#         x = self.layer2(x)
#         x = self.layer3(x)
#         x = self.layer4(x)

#         x = self.avgpool(x)
#         x = x.reshape(x.shape[0], -1)
#         x = self.fc(x)
#         return x

    
#     def _make_layer(self, block, num_residual_blocks, out_channels, stride):
#         identity_downsample = None
#         layers = []
#         if stride != 1 or self.in_channels != out_channels*4:
#             identity_downsample = nn.Sequential(nn.Conv2d(self.in_channels, out_channels*4, kernel_size=1, stride=stride),
#                                                 nn.BatchNorm2d(out_channels*4))
#         layers.append(block(self.in_channels, out_channels, identity_downsample, stride))
#         self.in_channels = out_channels*4 # 256

#         for i in range(num_residual_blocks - 1):
#             layers.append(block(self.in_channels, out_channels)) # 256 -> 64, 64*4 (256) again

#         return nn.Sequential(*layers)
    
import torch
import torch.nn as nn

class ResNetBlock(nn.Module):
    expansion = 1 # Unlike Bottleneck (4), ResNetBlock expansion is 1

    def __init__(self, in_channels, out_channels, identity_downsample=None, stride=1):
        super(ResNetBlock, self).__init__()
        # First 3x3 convolution
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        # Second 3x3 convolution
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.relu = nn.ReLU(inplace=True)
        self.identity_downsample = identity_downsample

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.identity_downsample is not None:
            identity = self.identity_downsample(identity)

        out += identity
        out = self.relu(out)
        return out

class VGGSkipBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(VGGSkipBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        # Shortcut to match dimensions if channels change
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = self.shortcut(x)
        
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        out += identity  # The "Skip" connection
        return self.relu(out)
    
class ResNet(ImageClassificationBase):
    def __init__(self, block, layers, image_channels, num_classes):
        super(ResNet, self).__init__()
        self.in_channels = 64
        
        # Initial Layer: Modified for efficiency
        self.conv1 = nn.Conv2d(image_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # ResNet-18 Layers (Each layer has 2 blocks for a total of 4*2*2 = 16 convs + initial + fc)
        self.layer1 = self._make_layer(block, 64,  layers[0], stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, out_channels, num_residual_blocks, stride):
        identity_downsample = None
        
        # ResNet-D Style Downsampling (Faster & More Accurate)
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            identity_downsample = nn.Sequential(
                nn.AvgPool2d(kernel_size=stride, stride=stride) if stride > 1 else nn.Identity(),
                nn.Conv2d(self.in_channels, out_channels * block.expansion, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(out_channels * block.expansion)
            )

        layers = []
        layers.append(block(self.in_channels, out_channels, identity_downsample, stride))
        self.in_channels = out_channels * block.expansion

        for _ in range(num_residual_blocks - 1):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

def ResNet18(img_channels=3, num_classes=10):
    return ResNet(ResNetBlock, [2, 2, 2, 2], img_channels, num_classes)
def ResNet50(img_channels=3, num_classes=10):
    return ResNet(ResNetBlock, [3, 4, 6, 3], img_channels, num_classes)

def ResNet101(img_channels=3, num_classes=10):
    return ResNet(ResNetBlock, [3, 4, 23, 3], img_channels, num_classes)

def ResNet152(img_channels=3, num_classes=10):
    return ResNet(ResNetBlock, [3, 8, 36, 3], img_channels, num_classes)



###########################################################
# 3. ResNeXt
###########################################################


# --------------------------------------------------
# Conv Block
# --------------------------------------------------
class ConvBNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


# --------------------------------------------------
# ResNeXt Bottleneck Block
# --------------------------------------------------
class ResNeXtBottleneck(nn.Module):
    expansion = 2  # ResNeXt expansion factor

    def __init__(
        self,
        in_channels,
        out_channels,
        stride=1,
        cardinality=32,
        base_width=4,
        downsample=None,
    ):
        super().__init__()

        width = int(out_channels * (base_width / 64.0)) * cardinality

        self.conv1 = ConvBNReLU(in_channels, width, 1, 1, 0)
        self.conv2 = ConvBNReLU(
            width,
            width,
            3,
            stride,
            1,
            groups=cardinality,
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(width, out_channels * self.expansion, 1, bias=False),
            nn.BatchNorm2d(out_channels * self.expansion),
        )

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.conv2(out)
        out = self.conv3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        return self.relu(out)

# --------------------------------------------------
# ResNeXt Network
# --------------------------------------------------
class ResNeXt(ImageClassificationBase):
    def __init__(
        self,
        layers,
        num_classes=10,
        in_channels=3,
        cardinality=32,
        base_width=4,
    ):
        super().__init__()

        self.in_channels = 64

        # Stem
        self.conv1 = ConvBNReLU(in_channels, 64, 7, 2, 3)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Stages
        self.layer1 = self._make_layer(64, layers[0], 1, cardinality, base_width)
        self.layer2 = self._make_layer(128, layers[1], 2, cardinality, base_width)
        self.layer3 = self._make_layer(256, layers[2], 2, cardinality, base_width)
        self.layer4 = self._make_layer(512, layers[3], 2, cardinality, base_width)

        # Head
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * ResNeXtBottleneck.expansion, num_classes)

        self._init_weights()

    def _make_layer(self, out_channels, blocks, stride, cardinality, base_width):
        downsample = None
        expanded_channels = out_channels * ResNeXtBottleneck.expansion

        if stride != 1 or self.in_channels != expanded_channels:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.in_channels,
                    expanded_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(expanded_channels),
            )

        layers = []
        layers.append(
            ResNeXtBottleneck(
                self.in_channels,
                out_channels,
                stride,
                cardinality,
                base_width,
                downsample,
            )
        )

        self.in_channels = expanded_channels

        for _ in range(1, blocks):
            layers.append(
                ResNeXtBottleneck(
                    self.in_channels,
                    out_channels,
                    1,
                    cardinality,
                    base_width,
                )
            )

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

# --------------------------------------------------
# Factory Functions
# --------------------------------------------------
def ResNeXt18(num_classes=10):
    return ResNeXt([2, 2, 2, 2], num_classes=num_classes)

def ResNeXt50(num_classes=10):
    return ResNeXt([3, 4, 6, 3], num_classes=num_classes)

def ResNeXt101(num_classes=10):
    return ResNeXt([3, 4, 23, 3], num_classes=num_classes)


###########################################################
# 3. DENSENET (Densely Connected Network)
###########################################################

class DenseBlock(nn.Module):
    def __init__(self, in_channels, growth_rate):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, growth_rate, kernel_size=3, padding=1, bias=False)

    def forward(self, x):
        # DenseNet uses Pre-Activation: BN -> ReLU -> Conv [cite: 10]
        out = self.conv1(F.relu(self.bn1(x)))
        return torch.cat([x, out], 1) # Concatenation [cite: 20]

class DenseNetCIFAR(ImageClassificationBase):
    def __init__(self, growth_rate=12, num_layers=12, OutputSize=10):
        super().__init__()
        self.in_channels = 16
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False)
        
        # A single Dense Block
        layers = []
        for i in range(num_layers):
            layers.append(DenseBlock(self.in_channels, growth_rate))
            self.in_channels += growth_rate
        self.dense_block = nn.Sequential(*layers)
        
        self.bn = nn.BatchNorm2d(self.in_channels)
        self.fc = nn.Linear(self.in_channels, OutputSize)

    def forward(self, x):
        out = self.conv1(x)
        out = self.dense_block(out)
        out = F.relu(self.bn(out))
        out = F.avg_pool2d(out, out.size(-1)) # Global Average Pooling
        out = out.view(out.size(0), -1)
        return self.fc(out)
    
    def create_densenet40():
    # DenseNet-40: 3 blocks of 12 layers each (plus 1 initial conv and 3 transitions/FC)
        return DenseNetCIFAR(growth_rate=12, block_layers=[12, 12, 12])