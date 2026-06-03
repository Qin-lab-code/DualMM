import torch
import numpy as np
from Model import Model
from Args import args
from DataHandler import DataHandler  # 请根据你的实际情况修改

def main():
    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")

    # 加载数据以初始化模型（根据你的实际情况调整）
    handler = DataHandler()
    handler.load_data()

    # 模型初始化
    model = Model(
        user_num=handler.n_user,
        item_num=handler.n_item,
        image_feature=handler.image_feat,
        text_feature=handler.text_feat,
        graph=handler.graph,
        adj_trn=handler.adj_trn,
        device=device
    )

    # 加载之前训练好的模型权重
    model.load_state_dict(torch.load('best_model.pt', map_location=device))
    model.to(device)
    model.eval()

    # 提取 Embeddings
    user_embedding = model.uEmbs.weight.data.cpu().numpy()
    item_embedding = model.iEmbs.weight.data.cpu().numpy()

    # 保存为 npy 文件
    np.save('best_user_embedding1.npy', user_embedding)
    np.save('best_item_embedding1.npy', item_embedding)

    print("Embeddings have been saved successfully as 'best_user_embedding.npy' and 'best_item_embedding.npy'.")

if __name__ == '__main__':
    main()
