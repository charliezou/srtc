# -*- coding: utf-8 -*-
"""
Created on Mon Aug  6 19:17:07 2018

@author: charliezou
"""
import pandas as pd
from data_help import load_data_csv, save_data, save_dict

#决赛数据生成
#comic_contest_final_page_activity_mini、comic_contest_final_user_activity_mini为从全量数据中抽取所在队目标用户的数据子集
#训练集文件格式：uin,feeed_1,feed2,...,feed_9,comic_1,...,comic_5,feed
#预测集文集格式：uin,feeed_1,feed2,...,feed_9,comic_1,...,comic_5
#wad_feed_map和wad_comic_map保存数据集中出现的所有feed和comic，用于映射id
def build_for_wad_official(doftime=20180818,  hist_len=9, comic_len =5,  traindays =12, isMini=True):
    N=hist_len
    M=comic_len 
    ftimeend = doftime-1
    ftimebegin=ftimeend-traindays
    if isMini:
        page_activity_df = load_data_csv('comic_contest_final_page_activity_mini')
        user_activity_df = load_data_csv('comic_contest_final_user_activity_mini')
    else:
        page_activity_df = load_data_csv('comic_contest_final_page_activity')
        user_activity_df = load_data_csv('comic_contest_final_user_activity')
        
    #点击feed数据，按日期排序
    click_feed_df = page_activity_df[page_activity_df.action_id==104].sort_values(['ftime'], ascending=False)
    click_feed_df = click_feed_df.drop_duplicates(['ftime', 'uin', 'feed_id'])
    print(len(click_feed_df))
    
    #阅读comic数据，按日期排序
    user_activity_df = user_activity_df.sort_values(['ftime'], ascending=False)
    user_activity_df = user_activity_df.drop_duplicates(['ftime', 'uin', 'comic_id'])
    print(len(user_activity_df))
    
    row=[]
    count=0
    zero_count=0
   
    feedset=set()
    comicset=set()
   
    #生成模型训练数据
    #traindays=12表示抽取最近12天的点击feed行为数据生成数据集
    for ftime in range(ftimeend, ftimebegin, -1):    
        click_feed_day_df = click_feed_df[click_feed_df.ftime==ftime]   
        
        #生成每个用户点击feed序列和阅读comic序列
        clicked_feed_dict = dict(click_feed_df[click_feed_df.ftime < ftime].groupby(['uin']).feed_id.apply(list))        
        user_activity_dict = dict(user_activity_df[user_activity_df.ftime < ftime].groupby(['uin']).comic_id.apply(list))  
           
        for _, click_feed in click_feed_day_df.iterrows():
            uin,feed_id = click_feed.uin,click_feed.feed_id
            
            clicklist = clicked_feed_dict[uin] if uin in clicked_feed_dict.keys() else []
            clickhist=clicklist[:N]
            
            comiclist= user_activity_dict[uin] if uin in user_activity_dict.keys() else[]
            comichist =comiclist[:M]
            
            if len(clickhist)+len(comichist)==0:
                zero_count = zero_count +1
            
            #feeds长度不足N，以0补全
            feedset = feedset | set(clickhist) | set([feed_id])            
            clickhist = clickhist if len(clickhist)==N else clickhist + [0]*(N-len(clickhist))
            cl=[int(clickhist[i]) for i in range(N)] 
            
            #comic长度不足M，以0补全
            comicset = comicset |  set(comichist)
            comichist = comichist if len(comichist)==M else comichist +[0]*(M-len(comichist))
            ml =[int(comichist[i]) for i in range(M)]
            
            row.append([uin]+ cl + ml + [int(feed_id)] )
            count =count +1
        print(ftime)        
    print(count)
    print(zero_count)
    
    cl_names=['feed_{}'.format(i) for i in range(N)] 
    ml_names=['comic_{}'.format(i) for i in range(M)]
    train_data_df = pd.DataFrame(row, columns=['uin'] + cl_names + ml_names + ['feed_id'])
    save_data(train_data_df, 'wad_train_data_{}_{}'.format(N,M))
    
    #生成目标预测数据    
    predict_user_df = load_data_csv('comic_contest_final_team_6')
    ftime=doftime
    row=[]
    zero_count=0
    count = 0
    clicked_feed_dict = dict(click_feed_df[click_feed_df.ftime < ftime].groupby(['uin']).feed_id.apply(list))             
    for _, predict_user in predict_user_df.iterrows():
        uin = predict_user.uin
        
        clicklist = clicked_feed_dict[uin] if uin in clicked_feed_dict.keys() else []
        clickhist=clicklist[:N]
        
        comiclist= user_activity_dict[uin] if uin in user_activity_dict.keys() else[]
        comichist =comiclist[:M]
        
        if len(clickhist)+len(comichist)==0:
            zero_count = zero_count +1
        
        feedset = feedset | set(clickhist) | set([feed_id])        
        clickhist = clickhist if len(clickhist)==N else clickhist + [0]*(N-len(clickhist))
        cl=[int(clickhist[i]) for i in range(N)] 
        
        comicset = comicset | set(comichist)
        comichist = comichist if len(comichist)==M else comichist +[0]*(M-len(comichist))
        ml =[int(comichist[i]) for i in range(M)]
           
        row.append([uin]+ cl + ml)        
        count =count +1
    print(count)
    print(zero_count)
    
    predict_data_df = pd.DataFrame(row, columns=['uin'] + cl_names + ml_names)    
    save_data(predict_data_df, 'wad_predict_data_{}_{}'.format(N,M))
        
    feeddict =  {label:idx+1 for idx,label in enumerate(feedset)}
    save_dict(feeddict, 'wad_feed_map_{}_{}'.format(N,M))
    
    comicdict =  {label:idx+1 for idx,label in enumerate(comicset)}
    save_dict(comicdict, 'wad_comic_map_{}_{}'.format(N,M))
    
if __name__ == "__main__":
    #生成数据文件
    build_for_wad_official(hist_len=9, comic_len = 5, traindays=12, isMini=True) 

