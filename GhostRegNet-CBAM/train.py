
import argparse
# 正常显示混淆矩阵
import sys

import numpy as np
import torch
from torch import nn

from utils.drawLoss import draw_loss
from utils.draw_acc import draw_acc
from utils.draw_pr import draw_pr
from utils.draw_roc import draw_roc
from utils.load_dataset import get_data_loader

np.set_printoptions(suppress=True)
# 忽略烦人的红色提示
import warnings
warnings.filterwarnings("ignore")

import pathlib
temp = pathlib.PosixPath
pathlib.PosixPath = pathlib.WindowsPath

import time
from torch.optim import SGD
from utils.confusion_matrix import ConfusionMatrix
from tqdm import tqdm
import os
import config

from model import create_regnet
# 指定显卡
if config.is_cuda:
    os.environ["CUDA_VISIBLE_DEVICES"] = config.gpu_id


device = torch.device(config.device if torch.cuda.is_available() else "cpu")

def train():
    t_loss=[]
    val_loss=[]
    t_acc = []
    val_acc = []



    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    print(f"using {device} device.")

    #todo 加载模型
    # 创建模型
    model = create_regnet(model_name='regnetx_4.0gf',num_classes=config.class_num)

    # 确认预训练权重文件存在
    assert os.path.exists(config.pre_weight), "weights file: '{}' not exist.".format(config.pre_weight)

    # 加载权重文件
    weights_dict = torch.load(config.pre_weight, map_location=device)
    weights_dict = weights_dict["model"] if "model" in weights_dict else weights_dict

    # 删除与分类层相关的权重
    for k in list(weights_dict.keys()):
        if "head.fc" in k:
            del weights_dict[k]

    # 加载预训练权重
    print(model.load_state_dict(weights_dict, strict=False))

    # 手动初始化分类层
    model.head.fc = nn.Linear(in_features=model.head.fc.in_features, out_features=config.class_num)

    model.to(device)


    # 模型的最好的准确率
    best_acc = 0

    #加载数据集
    train_loader, valid_loader = get_data_loader()

    #计算参数量
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('number of params', n_parameters)



    # 优化器和学习率调度器
    optimizer = SGD(params=model.parameters(), lr=config.lr, momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=30, eta_min=1e-6)




    loss_function = nn.CrossEntropyLoss()

    #定义混淆矩阵
    confusion_matrix = ConfusionMatrix(config.class_num)
    # 开始循环
    for i in range(1, config.max_epoch+1):


        # 分配学习率
        lr = scheduler.get_last_lr()
        print("{} epoch: {}, lr: {}".format(time.strftime("%Y-%m-%d %H:%M:%S"), i, lr))
        # 开始训练
        model.train()
        train_loss= 0
        confusion_matrix.__init__(config.class_num)

        optimizer.zero_grad()

        t_loader = tqdm(train_loader, file=sys.stdout)
        for inputs, labels in t_loader:
            if config.is_cuda:
                inputs = inputs.cuda()
                labels = labels.cuda()
            # 清空梯度值，否则在每次进行反向传播时都会累加
            outputs= model(inputs)


            # 计算loss和acc
            step_loss = loss_function(outputs, labels)
            train_loss += step_loss.item()

            #根据输出更新混淆矩阵
            confusion_matrix.update(outputs.argmax(1).cpu().numpy(), labels.cpu().numpy())
            # 反向传播
            step_loss.backward()

            t_loader.desc = "[train epoch {}] loss: {:.3f}, model acc: {:.3f}, lr: {:.8f}".format(
                i,
                train_loss / len(train_loader),
                confusion_matrix.acc(),
                optimizer.param_groups[0]["lr"]
            )


            # 梯度更新
            optimizer.step()
            optimizer.zero_grad()
            del (step_loss, inputs, outputs,labels)

        t_loss.append(train_loss / len(train_loader))
        scheduler.step()
        # 训练情况
        train_loss = train_loss / len(train_loader)
        train_acc = confusion_matrix.acc()
        t_acc.append(train_acc)

        # 开始测试
        model.eval()
        valid_loss = 0
        confusion_matrix.__init__(config.class_num)
        valid_loader = tqdm(valid_loader, file=sys.stdout)
        all_probs = []
        all_labels = []
        for inputs, labels in valid_loader:
            if config.is_cuda:
                inputs = inputs.cuda()
                labels = labels.cuda()

            outputs = model(inputs)

            step_loss = loss_function(outputs, labels)
            valid_loss += step_loss.item()

            confusion_matrix.update(outputs.argmax(1).cpu().numpy(), labels.cpu().numpy())
            all_probs.append(outputs.detach().cpu())
            all_labels.append(labels.detach().cpu())


            valid_loader.desc = "[valid epoch {}] loss: {:.3f}, model acc: {:.3f}".format(
                i,
                valid_loss / len(valid_loader),
                confusion_matrix.acc(),
            )
            del (step_loss, inputs, outputs, labels)
        val_loss.append(valid_loss / len(valid_loader))
        # 验证情况
        valid_loss = valid_loss / len(valid_loader)
        valid_acc = confusion_matrix.acc()
        val_acc.append(valid_acc)


        # 保存最好模型、最好准确率、最好混淆矩阵
        if best_acc < valid_acc:
            best_acc = valid_acc
            best_matrix = confusion_matrix.matrix
            best_report = confusion_matrix.report()
            save_model = {
                'epoch': i,
                'best_acc': best_acc,
                'best_matrix': best_matrix,
                'model': model,
                'model_state_dict': model.state_dict()
            }
            draw_roc(all_probs, all_labels)
            draw_pr(all_probs, all_labels)
            # TODO
            torch.save(save_model, "{}/{}.pth".format(config.save_path,config.net_name))
            print("{} epoch: best_model {}, train_loss: {:.6f}, train_acc: {:.4f},valid_loss: {:.6f}, valid_acc: {:.4f}"
                  .format(time.strftime("%Y-%m-%d %H:%M:%S"), i, train_loss, train_acc, valid_loss, valid_acc))
            print("{} epoch: {}, best_model matrix:\n{}".format(time.strftime("%Y-%m-%d %H:%M:%S"), i, confusion_matrix.matrix))
        # 保存这一轮训练和验证结果
        with open("{}/{}.csv".format(config.csv_path,config.net_name), "a", encoding="utf-8") as file:
           content = "{},{:.6f},{:.4f},{:.6f},{:.4f},{}\n" \
               .format(i, train_loss, train_acc, valid_loss, valid_acc, time.strftime("%Y-%m-%d %H:%M:%S"))
           file.write(content)

    draw_loss(t_loss, val_loss, config.max_epoch)
    draw_acc(t_acc, val_acc, config.max_epoch)
    print("best_acc:{}".format(best_acc))
    print("best_matrix:\n{}".format(best_matrix))
    print(best_report)


if __name__ == "__main__":
    train()











