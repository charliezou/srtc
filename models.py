# -*- coding: utf-8 -*-
"""
Created on Sun Aug 12 15:55:56 2018

@author: charliezou
"""

import csv
import numpy as np
from data_help import load_data_csv, load_dict

from keras.layers import Input,Embedding,Lambda,Dropout
from keras.models import Model
import keras.backend as K
from keras.optimizers import Adam

MODEL_NAME='wad'
SPECIAL_UIN = 6 #兜底数据的特殊uin

##加载数据
def get_official_data(hist_len,comic_len):
    page_activity_df = load_data_csv('comic_contest_final_page_activity_mini')     
    click_feed_df = page_activity_df[page_activity_df.action_id==104]
    click_feed_df = click_feed_df[['uin','feed_id']]
            
    wad_train_df = load_data_csv('wad_train_data_{}_{}'.format(hist_len,comic_len))    #训练集数据
    wad_predict_df = load_data_csv('wad_predict_data_{}_{}'.format(hist_len,comic_len)) #预测集数据
    
    predict_user_df = load_data_csv('comic_contest_final_team_6')       #目标用户集
    predict_item_df = load_data_csv('comic_contest_final_predict_item') #预测item集
            
    data_set = {'wad_train_df':wad_train_df, 'wad_predict_df': wad_predict_df,
                'predict_user_df':predict_user_df, 'predict_item_df':predict_item_df,
                'click_feed_df': click_feed_df,}    
    return data_set

class WAD:
    def __init__(self, data_set, word_size=32, nb_negative=128, epochs=4, batch_size=1024, hist_len=9, comic_len=5):               
        self.data_set = data_set
        self.word_size = word_size  #词向量维度
        self.nb_negative = nb_negative  #随机负采样的样本数
        self.nb_worker = 1  #读取数据的并发数
        self.nb_epoch = epochs  #迭代次数
        self.nb_sentence_per_batch = batch_size
        self.hist_len = hist_len   #用户历史点击feed长度N
        self.comic_len = comic_len  #用户历史阅读comic长度M
        
        self.preprocess()
        self.build_model()
        self.train_model() 

    def preprocess(self):        
        wad_train_df = self.data_set['wad_train_df']
        #feed的id映射，映射为1、2、3、...的id，0保留表示空记录               
        self.feed2id = load_dict('wad_feed_map_{}_{}'.format(self.hist_len,self.comic_len))
        self.feed2id[0] = 0
        self.feed_count=len(self.feed2id)        
        self.id2feed = {j:i for i,j in self.feed2id.items()}
        
        for i in range(self.hist_len):
            clname ='feed_{}'.format(i)
            wad_train_df[clname] = wad_train_df[clname].map(self.feed2id)        
        wad_train_df['feed_id'] = wad_train_df['feed_id'].map(self.feed2id)
        
        ##comic的id映射
        self.comic2id = load_dict('wad_comic_map_{}_{}'.format(self.hist_len,self.comic_len))
        self.comic2id[0] = 0
        self.comic_count=len(self.comic2id)        
        self.id2comic = {j:i for i,j in self.comic2id.items()}
        
        for i in range(self.comic_len):
            clname ='comic_{}'.format(i)
            wad_train_df[clname] = wad_train_df[clname].map(self.comic2id)                
                
        self.datas = wad_train_df.values        
        self.nb_data = self.datas.shape[0]
        print(self.datas.shape)
        print(self.datas[0])                     
        
    def data_generator(self): #数据生成器，用来生成每个batch， x1为历史feed序列，x2为历史comic序列，x3为点击feed
        np.random.shuffle(self.datas)
        while True:
            x1,x2,x3 = [],[],[]
            _ = 0
            for i in range(len(self.datas)):
                row = self.datas[i]
                x1.append(row[1:self.hist_len+1])                
                x2.append(row[self.hist_len+1:self.hist_len+self.comic_len+1])
                x3.append([row[self.hist_len+self.comic_len+1]]) 
                _ += 1
                if _ == self.nb_sentence_per_batch:
                    x1,x2,x3 = np.array(x1),np.array(x2),np.array(x3)
                    z = np.zeros((len(x1), 1))
                    yield [x1,x2,x3],z
                    x1,x2,x3 = [],[],[]
                    _ = 0   
                
    def build_model(self): 
        #用户历史点击feeds输入
        input_hist_feed_word = Input(shape=(self.hist_len,), dtype='int32')        
        self.hist_feed_embeding = Embedding(self.feed_count, self.word_size, name='histfeed2vec')
        input_hist_feed_vec = self.hist_feed_embeding(input_hist_feed_word)   
               
        #用户历史阅读comics输入
        input_hist_comic_word = Input(shape=(self.comic_len,), dtype='int32')        
        self.hist_comic_embeding = Embedding(self.comic_count, self.word_size, name='histcomic2vec')
        input_hist_comic_vec = self.hist_comic_embeding(input_hist_comic_word)
        
        #生成user向量
        input_user_vec = Lambda(lambda x: K.sum(K.concatenate(x, axis=1), axis=1), name='input_user_vec')([input_hist_feed_vec, input_hist_comic_vec])
                      
        #构造负样本，与目标样本组合
        target_feed_word = Input(shape=(1,), dtype='int32')
        negatives = Lambda(lambda x: K.random_uniform((K.shape(x)[0], self.nb_negative), 0, self.feed_count, 'int32'))(target_feed_word)
        feed_samples = Lambda(lambda x: K.concatenate(x),  name='samples')([target_feed_word,negatives]) 
        self.feed_embeding = Embedding(self.feed_count, self.word_size, name='feed2vec')
        
        #生成正样本和负样本的Items向量
        input_feed_vecs = self.feed_embeding(feed_samples)
        input_feed_vecs =  Dropout(0.3)(input_feed_vecs)
        
        #dot和softmax
        softmax =  Lambda(lambda x:K.softmax(K.batch_dot(x[0], x[1],axes=(2,1))))([input_feed_vecs,input_user_vec])

        learning_rate = 0.005
        self.model = Model(inputs=[input_hist_feed_word, input_hist_comic_word, target_feed_word], outputs=softmax)
        self.model.compile(loss='sparse_categorical_crossentropy', optimizer= Adam(learning_rate), metrics=['accuracy'])
        self.model.summary()
               
    def train_model(self):
        self.model.fit_generator(self.data_generator(), 
                            steps_per_epoch=self.nb_data / self.nb_sentence_per_batch, 
                            epochs=self.nb_epoch,
                            workers=1,
                            use_multiprocessing=False
                           )        
        self.hist_feed_vec = self.hist_feed_embeding.get_weights()[0]
        self.hist_comic_vec = self.hist_comic_embeding.get_weights()[0]             
        self.feed_vec = self.feed_embeding.get_weights()[0] 
                    
    def most_like(self, uin, hist_feed, hist_comic, topN=300, pos_feeds=None, neg_feeds=None):           
        v1 = np.sum([self.hist_feed_vec[self.feed2id[feed]] for feed in hist_feed], axis = 0)
        v2 = np.sum([self.hist_comic_vec[self.comic2id[comic]] for comic in hist_comic], axis = 0)
        v=v1+v2
        
        #计算内积，排序
        sims = np.dot(self.feed_vec, v)
        sort = sims.argsort()[::-1]
        
        #pos_feeds参与打分，neg_feeds不参与打分
        if pos_feeds is not None:
            sort = [i for i in sort[:] if self.id2feed[i] in pos_feeds]
        if neg_feeds is not None:
            sort = [i for i in sort[:] if self.id2feed[i] not in neg_feeds]
        
        #返回模型打分前topN的feed 
        if topN > 0:
            return [(self.id2feed[i],sims[i]) for i in sort[:topN]]
        else:
            return [(self.id2feed[i],sims[i]) for i in sort]        

    
def do_model(data_set, epochs=4, hist_len=9, comic_len=5, topN=300, output=False):   
    word_size=32
    nb_negative=128 
    epochs=epochs
    batch_size=2048 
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
        
    count=0
    filename = 'submission_'+MODEL_NAME    
    with open('./data/'+filename+'.txt', "w") as submission_file_handle_w:
        file_writer = csv.writer(submission_file_handle_w, delimiter='\t', quoting=csv.QUOTE_NONE, quotechar='', lineterminator='\n')
        
        #生成兜底数据
        feeds = model.most_like(SPECIAL_UIN, [0]*hist_len, [0]*comic_len , topN=-1, pos_feeds=predict_items, neg_feeds=set())
        for _, row in enumerate(feeds):
            (feed_id, score) = row
            file_writer.writerow([SPECIAL_UIN, int(feed_id), float(score)])             
        #生成预测数据       
        for _, predict_user in wad_predict_df.iterrows():
            uin = predict_user.uin
            hist_feed=[predict_user['feed_{}'.format(i)] for i in range(hist_len)]
            hist_comic=[predict_user['comic_{}'.format(i)] for i in range(comic_len)]
            
            neg_feeds = clicked_feed_dict[uin] if uin in clicked_uin_set else set() #过滤用户已点击的feeds，在预赛中可以小幅提升成绩
            if hist_feed[0]==0 and hist_comic[0]==0:    #无任何历史行为的用户不进行预测，均使用兜底数据
                continue
            count = count +1
            
            feeds = model.most_like(uin, hist_feed, hist_comic, topN=topN, pos_feeds=predict_items, neg_feeds=neg_feeds)
            for _, row in enumerate(feeds):
                (feed_id, score) = row
                file_writer.writerow([int(uin), int(feed_id), float(score)])       
    print(count)    
        
if __name__ == "__main__":  
    hist_len=9      #历史feed长度
    comic_len=5     #历史comic长度    
    data_set = get_official_data(hist_len=hist_len, comic_len=comic_len)     
    do_model(data_set, 4, hist_len=hist_len, comic_len=comic_len, topN=300, output=False) 


