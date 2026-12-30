import torch, torch.nn as nn

class Tsscd_FCN_H(nn.Module):
    def __init__(self, in_channels=10, out_channels=4):
        super().__init__()
        c1, c2, c3, c4 = 128, 256, 512, 1024
        self.layer1 = nn.Sequential(nn.Conv1d(in_channels, c1, 3, padding=1), nn.ReLU(inplace=True),
                                     nn.Conv1d(c1, c1, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool1d(2, stride=2, ceil_mode=True))
        self.layer2 = nn.Sequential(nn.Conv1d(c1, c2, 3, padding=1), nn.ReLU(inplace=True),
                                     nn.Conv1d(c2, c2, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool1d(2, stride=2, ceil_mode=True))
        self.layer3 = nn.Sequential(nn.Conv1d(c2, c3, 3, padding=1), nn.ReLU(inplace=True),
                                     nn.Conv1d(c3, c3, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool1d(2, stride=2, ceil_mode=True))
        self.layer4 = nn.Sequential(nn.Conv1d(c3, c4, 3, padding=1), nn.ReLU(inplace=True),
                                     nn.Conv1d(c4, c4, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool1d(2, stride=2, ceil_mode=True))
        self.score_1 = nn.Conv1d(c4, out_channels, 1)
        self.score_2 = nn.Conv1d(c3, out_channels, 1)
        self.score_3 = nn.Conv1d(c2, out_channels, 1)
        self.upsampling_2x = nn.ConvTranspose1d(out_channels, out_channels, 4, 2, 1, bias=False)
        self.upsampling_4x = nn.ConvTranspose1d(out_channels, out_channels, 4, 2, 1, bias=False)
        self.upsampling_8x = nn.ConvTranspose1d(out_channels, out_channels, 6, 4, 1, bias=False)

    def forward(self, x):
        input_size = x.size(2)
        h = self.layer1(x)
        s1 = self.layer2(h)
        s2 = self.layer3(s1)
        s3 = self.layer4(s2)
        s3 = self.score_1(s3)
        s3 = self.upsampling_2x(s3)
        s2 = self.score_2(s2)
        s2 = s2 + s3
        s2 = self.upsampling_4x(s2)
        s1 = self.score_3(s1)
        score = s1 + s2
        score = self.upsampling_8x(score)
        if score.size(2) != input_size:
            score = score[:, :, :input_size]
        return score
