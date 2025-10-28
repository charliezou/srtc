# -*- coding: utf-8 -*-
"""
Created on Mon Aug  6 19:17:07 2018

@author: charliezou
"""

import sys
import pandas as pd
import gc
import csv

def load_data_csv(filename, sep=',', header='infer'):
    try:
        print("Loading data: {} ...".format(filename))
        data = pd.read_csv('./data/'+filename+'.csv', sep=sep, header=header)
        print('Finished!')
        return data
    except IOError as e:
        print("ERROR: loading files unsuccessful")
        print(e)
        sys.exit(e.errno)
        
def save_data(data, filename, sep=',', header=True):
    data.to_csv('./data/'+filename+'.csv', sep=sep, header=header, index=False)
    print("saved {} data to file".format(filename))
    

def release_data(data):
    try:del data
    except:pass;gc.collect()
       
def save_submission(submission_list, filename):
    with open('./data/'+filename+'.txt', "w") as submission_file_handle:
        file_writer = csv.writer(submission_file_handle, delimiter='\t', quoting=csv.QUOTE_NONE, quotechar='', lineterminator='\n')
        for _, row in enumerate(submission_list):            
            file_writer.writerow([int(row[0]), int(row[1]), float(row[2])])            
    print("saved {} data to file".format(filename))
    
def load_submission(filename):
    print("Loading data: {} ...".format(filename))
    submission_list = []
    with open('./data/'+filename+'.txt', "r") as submission_file_handle:
        file_reader = csv.reader(submission_file_handle, delimiter='\t', quoting=csv.QUOTE_NONE, quotechar='', lineterminator='\n')
        for row in file_reader:            
            submission_list.append([int(row[0]), int(row[1]), float(row[2])])            
    print('Finished!')
    return submission_list

def save_dict(datadict, filename):
    with open('./data/'+filename+'.txt', "w") as file_handle:
        file_writer = csv.writer(file_handle, delimiter='\t', quoting=csv.QUOTE_NONE, quotechar='', lineterminator='\n')
        for key, value in datadict.items():            
            file_writer.writerow([key, value])            
    print("saved {} dict to file".format(filename))

def load_dict(filename):
    print("Loading data: {} ...".format(filename))
    with open('./data/'+filename+'.txt', "r") as file_handle:
        file_reader = csv.reader(file_handle, delimiter='\t', quoting=csv.QUOTE_NONE, quotechar='', lineterminator='\n')
        datadict = {int(row[0]):int(row[1])  for row in file_reader}                        
    print('Finished!')
    return datadict
