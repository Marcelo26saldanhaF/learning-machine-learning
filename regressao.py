#%%
import pandas as pd 

df=pd.read_excel("data/dados_cerveja_nota.xlsx")
# %%
df
# %%
from sklearn import linear_model

X=df[["cerveja"]]   # sempre e uma matriz DATAFRAME
y=df["nota"]    # sempre um vetor serie

reg=linear_model.LinearRegression()
reg.fit(X,y)

# %%
a,b=reg.coef_,reg.intercept_

# %%
print(a,b)
# %%

predict=reg.predict(X.drop_duplicates())

predict
# %%
import matplotlib.pyplot as plt

plt.scatter(x=X,y=y)
plt.plot(X.drop_duplicates(),predict,color="green")
plt.xlabel("Cerveja")
plt.ylabel("Nota")
plt.title("Relacao cerveja vs nota")
plt.grid()
plt.show()

# %%