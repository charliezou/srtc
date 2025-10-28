# -*- coding: utf-8 -*-
"""
Created on Sun Aug 12 15:55:56 2018

@author: charliezou

基于PyTorch重构的WAD模型
"""

import csv
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from data_help import load_data_csv, load_dict

MODEL_NAME = 'wad'
SPECIAL_UIN = 6  # 兜底数据的特殊uin

## 加载数据
def get_official_data(hist_len, comic_len):
    page_activity_df = load_data_csv('comic_contest_final_page_activity_mini')     
    click_feed_df = page_activity_df[page_activity_df.action_id == 104]
    click_feed_df = click_feed_df[['uin', 'feed_id']]
            
    wad_train_df = load_data_csv('wad_train_data_{}_{}'.format(hist_len, comic_len))    # 训练集数据
    wad_predict_df = load_data_csv('wad_predict_data_{}_{}'.format(hist_len, comic_len))  # 预测集数据
    
    predict_user_df = load_data_csv('comic_contest_final_team_6')       # 目标用户集
    predict_item_df = load_data_csv('comic_contest_final_predict_item')  # 预测item集
            
    data_set = {'wad_train_df': wad_train_df, 'wad_predict_df': wad_predict_df,
                'predict_user_df': predict_user_df, 'predict_item_df': predict_item_df,
                'click_feed_df': click_feed_df}    
    return data_set

class WADDataset(Dataset):
    """PyTorch数据集类"""
    def __init__(self, datas, hist_len, comic_len):
        self.datas = datas
        self.hist_len = hist_len
        self.comic_len = comic_len
        
    def __len__(self):
        return len(self.datas)
    
    def __getitem__(self, idx):
        row = self.datas[idx]
        x1 = row[1:self.hist_len + 1].astype(np.int64)  # 历史feed序列
        x2 = row[self.hist_len + 1:self.hist_len + self.comic_len + 1].astype(np.int64)  # 历史comic序列
        x3 = np.array([row[self.hist_len + self.comic_len + 1]], dtype=np.int64)  # 点击feed
        
        return torch.tensor(x1), torch.tensor(x2), torch.tensor(x3)

class WADModel(nn.Module):
    """PyTorch版本的WAD模型"""
    def __init__(self, feed_count, comic_count, word_size=32, nb_negative=128):
        super(WADModel, self).__init__()
        self.word_size = word_size
        self.nb_negative = nb_negative
        self.feed_count = feed_count
        
        # 嵌入层
        self.hist_feed_embedding = nn.Embedding(feed_count, word_size)
        self.hist_comic_embedding = nn.Embedding(comic_count, word_size)
        self.feed_embedding = nn.Embedding(feed_count, word_size)
        
        # Dropout层
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, hist_feed, hist_comic, target_feed):
        batch_size = hist_feed.size(0)
        
        # 用户历史点击feeds嵌入
        hist_feed_vec = self.hist_feed_embedding(hist_feed)  # [batch_size, hist_len, word_size]
        
        # 用户历史阅读comics嵌入
        hist_comic_vec = self.hist_comic_embedding(hist_comic)  # [batch_size, comic_len, word_size]
        
        # 生成用户向量 - 对历史feed和comic向量求和
        user_vec = torch.sum(hist_feed_vec, dim=1) + torch.sum(hist_comic_vec, dim=1)  # [batch_size, word_size]
        user_vec = user_vec.unsqueeze(1)  # [batch_size, 1, word_size]
        
        # 构造负样本
        negatives = torch.randint(0, self.feed_count, (batch_size, self.nb_negative), 
                                 device=hist_feed.device)  # [batch_size, nb_negative]
        
        # 组合正样本和负样本
        feed_samples = torch.cat([target_feed.unsqueeze(1), negatives], dim=1)  # [batch_size, 1 + nb_negative]
        
        # 生成正样本和负样本的Items向量
        feed_vecs = self.feed_embedding(feed_samples)  # [batch_size, 1 + nb_negative, word_size]
        feed_vecs = self.dropout(feed_vecs)
        
        # 计算点积和softmax
        scores = torch.bmm(feed_vecs, user_vec.transpose(1, 2))  # [batch_size, 1 + nb_negative, 1]
        scores = scores.squeeze(-1)  # [batch_size, 1 + nb_negative]
        
        # softmax
        softmax_output = torch.softmax(scores, dim=1)  # [batch_size, 1 + nb_negative]
        
        return softmax_output

class WAD:
    def __init__(self, data_set, word_size=32, nb_negative=128, epochs=4, batch_size=1024, hist_len=9, comic_len=5):               
        self.data_set = data_set
        self.word_size = word_size  # 词向量维度
        self.nb_negative = nb_negative  # 随机负采样的样本数
        self.nb_epoch = epochs  # 迭代次数
        self.batch_size = batch_size
        self.hist_len = hist_len   # 用户历史点击feed长度N
        self.comic_len = comic_len  # 用户历史阅读comic长度M
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"使用设备: {self.device}")
        
        self.preprocess()
        self.build_model()
        self.train_model() 

    def preprocess(self):        
        wad_train_df = self.data_set['wad_train_df']
        # feed的id映射，映射为1、2、3、...的id，0保留表示空记录               
        self.feed2id = load_dict('wad_feed_map_{}_{}'.format(self.hist_len, self.comic_len))
        self.feed2id[0] = 0
        self.feed_count = len(self.feed2id)        
        self.id2feed = {j: i for i, j in self.feed2id.items()}
        
        for i in range(self.hist_len):
            clname = 'feed_{}'.format(i)
            wad_train_df[clname] = wad_train_df[clname].map(self.feed2id)        
        wad_train_df['feed_id'] = wad_train_df['feed_id'].map(self.feed2id)
        
        ## comic的id映射
        self.comic2id = load_dict('wad_comic_map_{}_{}'.format(self.hist_len, self.comic_len))
        self.comic2id[0] = 0
        self.comic_count = len(self.comic2id)        
        self.id2comic = {j: i for i, j in self.comic2id.items()}
        
        for i in range(self.comic_len):
            clname = 'comic_{}'.format(i)
            wad_train_df[clname] = wad_train_df[clname].map(self.comic2id)                
                
        self.datas = wad_train_df.values        
        self.nb_data = self.datas.shape[0]
        print(self.datas.shape)
        print(self.datas[0])                     
        
    def build_model(self):
        self.model = WADModel(self.feed_count, self.comic_count, self.word_size, self.nb_negative)
        self.model.to(self.device)
        
        # 损失函数和优化器
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.005)
        
        print("模型结构:")
        print(self.model)
               
    def train_model(self):
        # 创建数据集和数据加载器
        dataset = WADDataset(self.datas, self.hist_len, self.comic_len)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, num_workers=1)
        
        self.model.train()
        
        for epoch in range(self.nb_epoch):
            total_loss = 0
            for batch_idx, (hist_feed, hist_comic, target_feed) in enumerate(dataloader):
                hist_feed = hist_feed.to(self.device)
                hist_comic = hist_comic.to(self.device)
                target_feed = target_feed.to(self.device)
                
                self.optimizer.zero_grad()
                
                # 前向传播
                output = self.model(hist_feed, hist_comic, target_feed)
                
                # 目标标签：正样本在第一个位置
                target_labels = torch.zeros(output.size(0), dtype=torch.long, device=self.device)
                
                # 计算损失
                loss = self.criterion(output, target_labels)
                
                # 反向传播
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
                
                if batch_idx % 100 == 0:
                    print(f'Epoch: {epoch+1}/{self.nb_epoch}, Batch: {batch_idx}, Loss: {loss.item():.4f}')
            
            avg_loss = total_loss / len(dataloader)
            print(f'Epoch {epoch+1} 完成, 平均损失: {avg_loss:.4f}')
        
        # 保存嵌入权重
        self.hist_feed_vec = self.model.hist_feed_embedding.weight.detach().cpu().numpy()
        self.hist_comic_vec = self.model.hist_comic_embedding.weight.detach().cpu().numpy()             
        self.feed_vec = self.model.feed_embedding.weight.detach().cpu().numpy()
                    
    def most_like(self, uin, hist_feed, hist_comic, topN=300, pos_feeds=None, neg_feeds=None):           
        # 将历史feed和comic转换为id
        hist_feed_ids = [self.feed2id[feed] for feed in hist_feed]
        hist_comic_ids = [self.comic2id[comic] for comic in hist_comic]
        
        # 计算用户向量
        v1 = np.sum([self.hist_feed_vec[feed_id] for feed_id in hist_feed_ids], axis=0)
        v2 = np.sum([self.hist_comic_vec[comic_id] for comic_id in hist_comic_ids], axis=0)
        v = v1 + v2
        
        # 计算内积，排序
        sims = np.dot(self.feed_vec, v)
        sort = sims.argsort()[::-1]
        
        # pos_feeds参与打分，neg_feeds不参与打分
        if pos_feeds is not None:
            sort = [i for i in sort[:] if self.id2feed[i] in pos_feeds]
        if neg_feeds is not None:
            sort = [i for i in sort[:] if self.id2feed[i] not in neg_feeds]
        
        # 返回模型打分前topN的feed 
        if topN > 0:
            return [(self.id2feed[i], sims[i]) for i in sort[:topN]]
        else:
            return [(self.id2feed[i], sims[i]) for i in sort]        


def do_model(data_set, epochs=4, hist_len=9, comic_len=5, topN=300, output=False):   
    word_size = 32
    nb_negative = 128 
    epochs = epochs
    batch_size = 2048 
    topN = topN
    
    model = WAD(data_set, word_size, nb_negative, epochs, batch_size, hist_len, comic_len)
    
    if not output:
        return
    
    click_feed_df = data_set['click_feed_df']
    clicked_feed_dict = dict(click_feed_df.groupby(['uin']).feed_id.apply(set))
    clicked_uin_set = set(click_feed_df.uin.unique())
            
    wad_predict_df = data_set['wad_predict_df']    
    predict_item_df = data_set['predict_item_df']        
    predict_items = set(predict_item_df.feed_id.unique())
        
    count = 0
    filename = 'submission_' + MODEL_NAME    
    with open('./data/' + filename + '.txt', "w") as submission_file_handle_w:
        file_writer = csv.writer(submission_file_handle_w, delimiter='\t', quoting=csv.QUOTE_NONE, quotechar='', lineterminator='\n')
        
        # 生成兜底数据
        feeds = model.most_like(SPECIAL_UIN, [0] * hist_len, [0] * comic_len, topN=-1, pos_feeds=predict_items, neg_feeds=set())
        for _, row in enumerate(feeds):
            (feed_id, score) = row
            file_writer.writerow([SPECIAL_UIN, int(feed_id), float(score)])             
        # 生成预测数据       
        for _, predict_user in wad_predict_df.iterrows():
            uin = predict_user.uin
            hist_feed = [predict_user['feed_{}'.format(i)] for i in range(hist_len)]
            hist_comic = [predict_user['comic_{}'.format(i)] for i in range(comic_len)]
            
            neg_feeds = clicked_feed_dict[uin] if uin in clicked_uin_set else set()  # 过滤用户已点击的feeds，在预赛中可以小幅提升成绩
            if hist_feed[0] == 0 and hist_comic[0] == 0:    # 无任何历史行为的用户不进行预测，均使用兜底数据
                continue
            count = count + 1
            
            feeds = model.most_like(uin, hist_feed, hist_comic, topN=topN, pos_feeds=predict_items, neg_feeds=neg_feeds)
            for _, row in enumerate(feeds):
                (feed_id, score) = row
                file_writer.writerow([int(uin), int(feed_id), float(score)])       
    print(count)    
        
if __name__ == "__main__":  
    hist_len = 9      # 历史feed长度
    comic_len = 5     # 历史comic长度    
    data_set = get_official_data(hist_len=hist_len, comic_len=comic_len)     
    do_model(data_set, 4, hist_len=hist_len, comic_len=comic_len, topN=300, output=False)