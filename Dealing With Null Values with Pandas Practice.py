#!/usr/bin/env python
# coding: utf-8

# 
#  # Dealing With Null Values Solution Notebook.
#  <br>
#  <br>
#  It's time to get your hands dirty dude!!
#  -Bit mL

# 
# 

# # Import Libraries

# In[3]:


import numpy as np
import pandas as pd


#  Python list <b>headers</b> containing name of headers 
# 

# In[4]:


# These are the headers which you need to link to your dataset.
headers = ["symboling","normalized-losses","make","fuel-type","aspiration", "num-of-doors","body-style",
         "drive-wheels","engine-location","wheel-base", "length","width","height","curb-weight","engine-type",
         "num-of-cylinders", "engine-size","fuel-system","bore","stroke","compression-ratio","horsepower",
         "peak-rpm","city-mpg","highway-mpg","price"]


# # Import Datasets

# Use the Pandas method <b>read_csv()</b> to load the data from the web address. Set the parameter  "names" equal to the Python list "headers".
# 

# In[11]:


df = pd.read_csv('car_dataset.data', names = headers)
df


#  Use the method <b>head()</b> to display the first five rows of the dataframe. 
# 

# In[6]:


# To see what the data set looks like, we'll use the head() method.
df.head(15)


# In[10]:


df.info()


# As we can see, several question marks appeared in the dataframe; those are missing values which may hinder our further analysis. 
# 
# <div>So, how do we identify all those missing values and deal with them?</div> 
# 
# <b>How to work with missing data?</b>
# 
# Steps for working with missing data:
# 
# <ol>
#     <li>Identify missing data</li>
#     <li>deal with missing data</li>
#     <li>correct data format</li>
# </ol>
# 

# <h1 id="identify_handle_missing_values">Identify and handle missing values</h1>
# 
# <h2 id="identify_missing_values">Identify missing values</h2>
# <h3>Convert "?" to NaN</h3>
# In the car dataset, missing data comes with the question mark "?".
# We replace "?" with NaN (Not a Number), which is Python's default missing value marker, for reasons of computational speed and convenience. Here we use the function: 
#  <pre>.replace(A, B, inplace = True) </pre>
# to replace A by B
# 

# In[14]:


df.replace("?",np.nan,inplace=True)
df
# replace "?" to NaN
df.info()


# Identify_missing_values
# 
# <h2>Evaluating for Missing Data</h2>
# 
# The missing values are converted to default. We use the following functions to identify these missing values. There are two methods to detect missing data:
# 
# <ol>
#     <li><b>.isnull()</b></li>
#     <li><b>.notnull()</b></li>
# </ol>
# The output is a boolean value indicating whether the value that is passed into the argument is in fact missing data.
# 

# In[30]:


df.isnull()


# In[21]:


missing_values=df.isnull()
missing_values
for columns in headers:
    print(columns)
    print(missing_values[columns].value_counts())


# "True" stands for missing value, while "False" stands for not missing value.
# 

# <h2>Count missing values in each column</h2>
# <p>
# Using a for loop in Python, we can quickly figure out the number of missing values in each column. As mentioned above, "True" represents a missing value, "False"  means the value is present in the dataset.  In the body of the for loop the method  ".value_counts()"  counts the number of "True" values. 
# </p>
# 

# In[ ]:


df.


# Based on the summary above, each column has 205 rows of data, seven columns containing missing data:
# 
# <ol>
#     <li>"normalized-losses": 41 missing data</li>
#     <li>"num-of-doors": 2 missing data</li>
#     <li>"bore": 4 missing data</li>
#     <li>"stroke" : 4 missing data</li>
#     <li>"horsepower": 2 missing data</li>
#     <li>"peak-rpm": 2 missing data</li>
#     <li>"price": 4 missing data</li>
# </ol>
# 

# <h2 id="deal_missing_values">Deal with missing data</h2>
# <br>
# <h3>How to deal with missing data?</h3>
# 
# <ol>
#     <li>drop data<br>
#         a. drop the whole row<br>
#         b. drop the whole column
#     </li>
#     <li>replace data<br>
#         a. replace it by mean<br>
#         b. replace it by frequency<br>
#     </li>
# </ol>
# 

# Whole columns should be dropped only if most entries in the column are empty. In our dataset, none of the columns are empty enough to drop entirely.
# We have some freedom in choosing which method to replace data; however, some methods may seem more reasonable than others. We will apply each method to many different columns:
# 
# <b>Replace by mean:</b>
# 
# <ul>
#     <li>"normalized-losses": 41 missing data, replace them with mean</li>
#     <li>"stroke": 4 missing data, replace them with mean</li>
#     <li>"bore": 4 missing data, replace them with mean</li>
#     <li>"horsepower": 2 missing data, replace them with mean</li>
#     <li>"peak-rpm": 2 missing data, replace them with mean</li>
# </ul>
# 
# <b>Replace by frequency:</b>
# 
# <ul>
#     <li>"num-of-doors": 2 missing data, replace them with "four". 
#         <ul>
#             <li>Reason: 84% sedans is four doors. Since four doors is most frequent, it is most likely to occur</li>
#         </ul>
#     </li>
# </ul>
# 
# <b>Drop the whole row:</b>
# 
# <ul>
#     <li>"price": 4 missing data, simply delete the whole row
#         <ul>
#             <li>Reason: price is what we want to predict. Any data entry without price data cannot be used for prediction; therefore any row now without price data is not useful to us</li>
#         </ul>
#     </li>
# </ul>
# 

# <h3>Calculate the average of the normalized-losses column </h3>
# 

# In[24]:


average_normal_loss=df['normalized-losses'].astype("float").mean()
average_normal_loss


# <h3>Replace "NaN" by mean value in "normalized-losses" column</h3>
# 

# In[29]:


df['normalized-losses'].replace(np.nan,average_normal_loss)


# <h3>Calculate the mean value for 'bore' column</h3>
# 

# In[ ]:





# <h3>Replace NaN by mean value for bore column</h3>
# 

# In[ ]:





# <h3>Calculate the mean value for 'stroke' column</h3>

# In[4]:


# Write your code below and press Shift+Enter to execute 


# <h3>Replace NaN by mean value for stroke column</h3>

# In[ ]:





# <details><summary>Click here for the solution</summary>
# 
# ```python
# #Calculate the mean vaule for "stroke" column
# avg_stroke = df["stroke"].astype("float").mean(axis = 0)
# print("Average of stroke:", avg_stroke)
# 
# # replace NaN by mean value in "stroke" column
# df["stroke"].replace(np.nan, avg_stroke, inplace = True)
# ```
# 
# </details>
# 

# <h4>Calculate the mean value for the  'horsepower' column:</h4>
# 

# In[ ]:





# <h4>Replace "NaN" by mean value:</h4>
# 

# In[ ]:





# <h4>Calculate the mean value for 'peak-rpm' column:</h4>
# 

# In[ ]:





# <h4>Replace NaN by mean value:</h4>
# 

# In[ ]:





# <br>
# 
# ## Alright you have done great job till now, but its not finished yet dude!!!
# <br>
# 
# <ul>
# <li>Now we have done for replacing with mean.</li>
# <li>Its time to replace null values with most frequent values </li>
# <li>We will do this for num-of-doors column</li>
# </ul>

# <h4>Find the most frequent value for num of doors</h4>

# In[ ]:





# <h4>We can see that four doors are the most common type. We can also use the ".idxmax()" method to calculate for us the most common type automatically:</h4>
# 

# In[ ]:





# <h4>The replacement procedure is very similar to what we have seen previously</h4>
# 

# In[5]:


#replace the missing 'num-of-doors' values by the most frequent 


# ## Finally, let's drop all rows that do not have price data:
# 

# In[6]:


# simply drop whole row with NaN in "price" column


# reset index, because we droped two rows


# <h2> Lets Check It</h2>

# In[ ]:





# Hurrey!!!
# Now we have our dataset with no missing values.
# <br>
# Isn't It?

# <br>
# <br>
# 
# # REALLY IT WAS A GREAT JOB DUDE!!! 
# <h4>LETS START LEARNING DATA FORMATING & DATA STANDARDIZATION.</h4>
# <h4>There you will learn how to correct the data types of each columns in proper way. </h4>
# <br>
# <br>
# 
# # Bit ML
# <h4>We make complex simple.</h4>
# <h4>It's Easy If you learn like this.</h4>
# 
# # Thank you So much.
