import os
import json

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
import config
import matplotlib
matplotlib.use('TkAgg')
from model import create_regnet


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    data_transform = transforms.Compose(
        [transforms.Resize((224, 224)),
         transforms.ToTensor(),
         transforms.Normalize(config.dataset_mean, config.dataset_std)]
    )

    #TODO：加载测试图片
    img_path = "D:/Users/29638/PycharmProjects/ImageClassification/test.png"
    assert os.path.exists(img_path), "file: '{}' dose not exist.".format(img_path)
    img = Image.open(img_path)
    img = img.convert("RGB")

    plt.imshow(img)
    # [N, C, H, W]
    img = data_transform(img)
    # expand batch dimension
    img = torch.unsqueeze(img, dim=0)
    # TODO：读取类别映射
    class_path = np.load('/ResNet/idx_to_labels.npy', allow_pickle=True)
    class_indict = class_path.item()

    # create model
    model = create_regnet(num_classes=config.class_num).to(device)

    # TODO：加载模型权重
    weights_path = "D:\\Users\\29638\\PycharmProjects\\ImageClassification\\weight\\save\\trouble.pth"
    assert os.path.exists(weights_path), "file: '{}' dose not exist.".format(weights_path)
    model.load_state_dict(torch.load(weights_path),strict=False)

    model.eval()
    with torch.no_grad():
        # 预测类别
        output = torch.squeeze(model(img.to(device))).cpu()
        predict = torch.softmax(output, dim=0)
        predict_cla = torch.argmax(predict).numpy()

    print_res = "class: {}   prob: {:.3}".format(class_indict[int(predict_cla)],
                                                 predict[int(predict_cla)].numpy())
    plt.title(print_res)
    for i in range(len(predict)):
        print("class: {:10}   prob: {:.3}".format(class_indict[i],
                                                  predict[i].numpy()))
    plt.show()


if __name__ == '__main__':
    main()
