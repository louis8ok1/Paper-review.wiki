
# Abstract
**predictive maintenance**致力於最大限度提升工程系統的可用性，  
在過去十年中，機器學習已開始在預測機器故障的領域發揮關鍵作用，從而有助於預測性維護。  
已經提出了充分的方法來利用基於從工程系統獲得的感官數據的機器學習。  
傳統上，這些是基於資料的特徵工程，然後應用傳統的機器學習算法。   
最近提出了能夠**自動提取特徵**的深度學習方法。  
1. 在本文中，我們將各種不同的傳統機器學習和深度學習方法與具有代表性的預測性維護數據集進行比較，並研究它們的差異。  
2. 在深度學習方法中，我們包含了一種尚未經過預測性維護測試的新方法：`時間卷積神經網絡`(the temporal convolutional neural network.)。  

3. 我們比較了不同規模的訓練數據集的方法。
   結果表明，當數據稀缺時，時間卷積網絡的性能優於應用於預測性維護的常見深度學習方法。 
***
# I. Introduction
> Predictive maintenance(**PdM**)開始被大量使用來替代傳統方法，例如:**Corrective maintenance** or 
> **Scheduled predictive maintenance**，用於汽車工業、航空航天和許多其他領域。  

他可以最大限度地提高工程系統的運行可用性並防止因計畫外維護而導致的停機，從而降低成本並提高安全性。

有兩個PdM solutions:
1. model-based
2. data-driven

然而使用**model-based**需要廣泛的領域知識，所以這邊就能呈現出使用**data-driven**的好處，**data-driven**嘗試從數據中自動學習預測模型，使其對廣泛的PdM問題有用，基本上深度學習模型需要大量數據，小量數據就需要使用一些feature工程來輔助，針對 PdM 問題提出了許多深度學習解決方案，例如風力渦輪機的剩餘使用壽命估計或滾動軸承的退化評估。  
但是眾所周知深度學習技術需要對大量標記數據進行適當訓練，但是可能預測目標不太平衡，造成難training。  
作者在這篇paper比較應用在PdM的深度學習方法(LSTM)在scarce sensor data以及使用特徵工程的機器學習模型(RF和decision tree)他們兩者的表現。還有提出新的深度學習架構--**時間卷積網路**，不過此模型尚未在現實生活中的PdM問題進行評估。
這是一種新的比較，因為之前的工作只展示了在大型或模擬數據及上深度學習的性能，或者沒有使用深度學習。 
作者使用液壓系統狀態監測數據集用來評估機器學習技術。那此數據集也被多次分成不同大小來訓練模型。  
_對於深度學習算法，作者不使用特徵工程。機器學習則是有結合從sensor中提取的簡單特徵。_ 
使用固定大小沒有經過處理的測試集來比較他們的性能。最後就是透過每個演算法在測試數據上獲得的準確率曲線和訓練數據大小進行比較，以比較訓練集大小如何影響其性能。  
***
# II. Related Work 
1. LSTMs[8]和CNN[4]預測風力渦輪積的剩餘使用壽命。沒有提提供人和關於訓練集大小對其性能影響的分析。
2. LSTMs[5]評估滾動軸承的退化，他只有與其他深度學習模型進行比較，而沒有考慮更簡單的機器學習算法。
3. TCN topology實驗使這篇paper成為第一個應用在PdM上的實驗。
4. [1]–[3]為利用機器學習做PdM，可是並未和深度學習比較，並且也沒有顯示在scarce data上的效率。
5. 液壓系統datasets只有使用不同的機器學習方法[9]，並且都有使用feature engineering(特徵工程)，且沒有使用深度學習。  

所以本paper就是在加上深度學習方法。 
# III. Methodology 
## A. Process 
> 本節就是先從high level來解釋作者透過給定的原始數據及來設置和訓練不同的機器學習模型。

> 再來就是詳細介紹包括 LSTM 和 TCN 拓撲在內的各個算法、它們的結構、優點和缺點。

先從PdM數據集開始講解，
1. 假設有p個隨時間測量的傳感器值。
2. 所有的方法都假設一個等距時間線沒有大量missing value，將原始數據集恢復到單一的採樣頻率∆t。
3. ∆t在不丟失太多有用的fine-grained(細粒度) information和不遭受missing value之間取得平衡。  
4. 為了在每一步(每個長度為Δt的間隔上)創建values，作者使用簡單的統計來總結signal。
5. 在每個time window中，我們提取4個統計特徵。 
> * 平均值
> * 標準差
> * 最小值
> * 最大值

![](https://github.com/louis8ok1/Paper-review/blob/main/picture/FIGURE2.JPG) 
>  Fig. 2. Summarization of signals with different sampling rates using a time
window.  
>  * 可以看到不同訊號他們取一樣的time window(i.e,∆t)   
>  * 各自訊號都擁有自己的四個features  
>  * **所以共有4*P個特徵(P個sensors讀出的signals)**  
這些特徵通常用於signal處理任務並且計算速度快，在提取統計特徵後它們會經過normalization過程。
>做標準化的原因有以下兩點: 
>   1. **特徵間的單位（尺度）可能不同**，一個特徵的變化範圍可能是([1000, 10000])，另一個特徵的變化範圍可能是([-0.1, 0.2])，在進行距離有關的計算時，單位的不同會導致計算結果的不同，尺度大的特徵會起決定性作用，而尺度小的特徵其作用可能會被忽略，**為了消除特徵間單位和尺度差異的影響，以對每維特徵同等看待，需要對特徵進行歸一化**。
>    
>   2. 原始特徵下，**因尺度差異，其損失函數的等高線圖可能是橢圓形**，梯度方向垂直於等高線，下降會走zigzag路線，而不是指向local minimum。通過對特徵進行zero-mean and unit-variance變換後，其損失函數的等高線圖更接近圓形，梯度下降的方向震蕩更小，收斂更快，如下圖所示，圖片來自Andrew Ng。  
> ![](https://s2.ax1x.com/2019/10/30/K4ZoHf.png)  

***
![](https://github.com/louis8ok1/Paper-review/blob/main/picture/Figure1.JPG) 
> 1. 可以看到Deep Learning的training set和test set**不經過feature engineering**，直接訓練模型和測試它。  
> 2. 機器學習的方法則是會經過feature engineering再訓練。
> 3. 作者提出的新方法跟第二點的過程類似。   
## B. LSTM

1. LSTM是一種深度學習拓樸，其實它就是RNN的延伸，它使用gate cells來選擇進入hidden state的信息，增加"remembering"過去訊息的能力。  
2. 減輕訓練過程中梯度不穩定的問題。





