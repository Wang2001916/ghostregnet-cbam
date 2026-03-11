import torch
from torchvision import transforms
from torch.utils.data import DataLoader
from DenseNet.model import densenet121,densenet169,densenet201,densenet161,load_state_dict
import config
from torchvision.datasets import ImageFolder
from torchvision.transforms import transforms
from model import create_regnet

# 定义设备
from utils.confusion_matrix import ConfusionMatrix

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 定义测试集数据转换
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),  # 调整图像大小为 224x224
    transforms.ToTensor(),           # 转换为 PyTorch 张量
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # 标准化/
])

#todo: 加载测试集
test_dataset = ImageFolder(root=config.test_path, transform=test_transform)

test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)

#todo: 加载模型
model = create_regnet(num_classes=config.class_num)  # 使用你的 densenet 模型类加载模型

checkpoint = torch.load(f"{config.save_path}/{config.net_name}.pth", map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.to(device)

#定义混淆矩阵
confusion_matrix = ConfusionMatrix(config.class_num)

model.eval()

# 测试模型
correct = 0
total = 0
with torch.no_grad():
    confusion_matrix.__init__(config.class_num)
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)

        # 根据输出更新混淆矩阵
        confusion_matrix.update(outputs.argmax(1).cpu().numpy(), labels.cpu().numpy())


# print('Accuracy on the test set: {:.2f}%'.format(100 * correct / total))
print('Accuracy on the test set: {:.4f}%'.format(confusion_matrix.acc()))
print('confusion matrix')
print(confusion_matrix.matrix)
print(confusion_matrix.report())