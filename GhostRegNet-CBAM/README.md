#模型训练

-----------
1.将数据集分为训练集和验证集放在**data**文件夹下  
2.下载好模型的预训练权重，将预训练权重保存到**weight**文件夹下，预训练权重下载地址：     
`https://pan.baidu.com/s/1XTo3walj9ai7ZhWz7jh-YA 密码: 8lmu`     
3.修改**config.py**中的参数：
1. 修改模型名称**net_name**
2. 修改模型分类类别数**class_num**
3. 修改训练集和验证集的存放路径**tra_path,val_path**
4. 每一轮的训练及测试结果会保存到.csv文件中，修改.csv文件的保存路径**save_path**
5. 修改最好模型的保存路径**save_path**   
6. 修改预训练权重的路径**pre_weight**   

3.在**train.py**文件中选择好要运行的模型并运行
1. 选择想要运行的模型变体：修改**model = create_regnet(model_name='RegNetX_200MF',num_classes=config.class_num)**中参数model_name的值。
2. 模型变体见**model.py**中的**model_cfgs**变量。

#模型测试

-----------
1.在**predict.py**中修改测试图片的路径**img_path**   
2.在**predict.py**中修读取类别映射的路径**class_path**   
3.在**predict.py**中修加载模型权重的路径**weights_path**，将其改为训练过程中保存的最好模型的路径 