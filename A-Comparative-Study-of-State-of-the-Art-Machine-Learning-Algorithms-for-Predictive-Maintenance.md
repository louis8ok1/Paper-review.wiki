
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
3. PdM領域裡，[5][8]顯示LSTM的優點，所以作者決定加入LSTM。  
4. input:4P 
## C. TCN  
> LSTM一直是用於語音識別或自然語言處理等時間序列問題的最先進的深度學習拓撲，在2019提出了新的深度架構，即時間卷積> > 網路(Temporal Convolutional Network [7])，在許多經典的序列建模問題顯示出比LSTM更好的結果。  
> 在這些經典任務中，TCN以更少的參數獲得了更好的性能。  

### Q:TCN是什麼?  
> 卷積神經網路家族的一員，帶有時序功能!  



Ans: TCN主要可以解決時序的模式識別(Time Series Discovery)問題，模型架構由1D的**全連接層**(Fully Convolution Network)和**卷積層**組成。其中卷積層結合了因果卷積層(Causal Network)與擴張卷積(Dilated Network)兩種結構。  

作為一個新的序列分析 model 它的特點主要有兩個：  
1. 其卷積網路層層之間是有因果關係的，_意味著不會有“漏接”的歷史資訊或是未來資料的情況發生_，即便 LSTM 它有記憶門，也無法完完全全的記得所有的歷史資訊，更何況要是該資訊無用了就會逐漸被遺忘。  
> 代表causal Network只能保證每個時間位置 t 的輸出都是 t 之前輸入的唯一函數，因此它無法根據未來的輸入預測 t 處的值。  

2. 這個 model 的架構可以伸縮自如的調整成任何長度，並可以根據輸出端需要幾個介面就 mapping 成對應的樣子，這點和 RNN 的框架意思相同，非常的 flexible。    
> 當d=1時，residual block就變成普通卷積層。
### TCN. Causal Convolutions  

為了建構出上面提到的 TCN 兩個特點，其採用了對應機制分別是如下：  

1. Causal Convolutions 思維可以用來應付“不漏接”的初衷，卷積層在 t 時間的 output 只與當層和前一個層的元素做卷積。  
2. 1D 的 fully-convolutional network (FCN) ，讓每個輸出層都可以保持和輸入層一樣多的長寬被繼續傳遞，使用的手法是 zero padding，和之前的 CNN architecture 建構方法如出一轍。  
> 只是 TCN 也有一個缺點，如果要讓 model 能把非常久遠的元素內容也納入其中考慮的話，那麼神經網路的深度就必須也跟著很深才可以，好在藉助現在的 GPU 並行運算處理的速度，可以輕鬆的完成如此“深邃”的計算框架。  

[詳細介紹](https://zhuanlan.zhihu.com/p/69919158)  

Dilated convolution  
![Dilated convolution](https://github.com/louis8ok1/Paper-review/blob/main/picture/Dilated%20convolution.JPG)  

### D. Traditional Machine Learning Algorithms  
除了深度學習架構之外，還有在行業中廣泛使用的基本機器學習算法。它們以其簡單性而聞名，與深度學習模型相比，需要調整的參數和超參數更少，並且需要更少的數據來訓練。  

從這些模型中，我們選擇了三種代表不同類型算法的模型：**decision tree, random forest和 K-nearest neighbors**，將它們的性能與深度學習算法進行比較，並用作稀缺數據情況的基線。  

但是這三個演算法都不是針對sequential data專門設計的，為了將他們應用於PdM問題，我們需要執行特徵工程。

作者選擇將時間序列減少為單個統計特徵。

***  

## IV. EXPERIMENTS

> 在本節中，我們詳細介紹了實驗設置，包括使用的數據以及用於每個演算法的參數，我們還解釋了有關模型訓練和測試的詳細信息。  

### A. Hydraulic System Sensor Dataset  

液壓系統傳感器數據集[9]由安裝在液壓試驗台上的傳感器集合的測量值組成。  
1. 6個壓力傳感器(PS)  
2. 4個溫度傳感器（TS）  
3. 2個體積流量傳感器（FS）  
4. 1個振動傳感器（VS）  
5. 1個冷卻效率（CE） 
6. 1個冷卻功率（CP）
7. 1個效率因子 (SE)  
> PS 的測量速率為 100 Hz，FS 為 10 Hz，所有其他為 1 Hz。 

**預測目標是泵內部洩漏，可以標記為無洩漏、弱洩漏和嚴重洩漏**，從而產生三個不同的classes。  

Label被註釋為每1分鐘一個cycle，總共有2205個cycle。因此，對於每個cycle，我們使用 4 個簡單的統計特徵總結傳感器測量結果：最小值和最大值、平均值和標準偏差，如第 III-A 部分所述。在這一步之後，最終每個週期有 64 個特徵（16個傳感器 X 4個特徵）。圖 4 說明了每個類如何分佈在一些不同的特徵上。對於 TCN 和 LSTM，我們使用 6 秒的時間窗口 ∆t，因此每個特徵都以 10 個時間步長進行總結。

### B. Training and Testing
  
為了在數據稀少的場景下評估演算法，我們使用不同大小的訓練集對其進行訓練，並在固定大小的測試集上對其進行測試。  

TCN和LSTM的optimization algorithm **Adam** [13]、 initial learning rate of 0.01 for 200 epochs.  
Objective function used for both is the** cross-entropy**.  

1. LSTM的output會輸出3個不同classes的機率值，那final output就是使用**softmax**來決定。  

2. TCN使用8個filters of 3 stacked dilated convolutions, with dilations 1, 2 and 4, and kernels of size 2. 
   最上層就是使用帶有softmax的全連結層，和LSTM很像。  

3. Decision tree使用Gini impurity作為標準來選擇每個node的分裂屬性。  

4. Random forest使用10顆基於Gini impurity的decision tree。  

5. KNN，k設定為1。  
以上演算法的比較是使用基於在測試即上獲得的classification error，該指標定義為1-accuracy。所以**acc越高，誤差越小**。  

***

## V. RESULTS  

在本節中，我們展示了從前面描述的實驗中獲得的結果，目的是評估 TCN 和 LSTM 在真實 PdM 用例中的性能，與使用特徵工程的方法相比，數據相當有限。  

###  A. Comparative Results  

首先，作者展示了使用傳統機器學習的結果，並將結果作為深度學習的baseline。   

![](https://ieeexplore.ieee.org/mediastore_new/IEEE/content/media/8975711/9002648/9003044/silve5-p8-silve-large.gif)  
 
> 1. 可以看到RF比DT的classification error還要低，它與kNN有著差不多的性能。  
> 2. 那也可以發現一開始樣本不多造成training的error很低但是test的error很高。隨者樣本數變多，test的error變低。  

深度學習方法的結果如圖6所示:  
![](https://ieeexplore.ieee.org/mediastore_new/IEEE/content/media/8975711/9002648/9003044/silve6-p8-silve-large.gif)  

> 1. 可以看到TCN和LSTM的error都蠻高的，尤其LSTM最差，用更複雜的結構更慘，可以看到training和testing性能差異很小，是由於   
     regularization的原因。
> 2. TCN可以看到資料量一多，error就大幅下降(因為要學習的weight減少)，所以作者相信只要提供更多的訓練數據就可以讓準確率大      
     幅上升。

![](https://ieeexplore.ieee.org/mediastore_new/IEEE/content/media/8975711/9002648/9003044/silve.t1-p8-silve-large.gif)  
> 可以發現機器學習在資料量小的表現上比TCN和LSTM好，不過一旦資料量多TCN會慢慢接近baseline。  
> 資料多，LSTM一樣爛。

***

## VI. CONCLUSION
這篇paper使用了兩個深度學習來和傳統的機器學習方法來比較。結果顯示當資料量小的時候使用機器學習+簡單的特徵工程技巧就可以在PdM領域上有良好的表現。  

最重要的是，當TCN和LSTM比較時就可以看到，TCN在資料稀少的時候也能有良好的性能，相反地，LSTM沒辦法做到。此原因作者是說LSTM
gate的參數過多的原因導致。

另一方面，TCN由於它裡面的架構，stacked dilated convolutions讓他能有效的學習sensors和目標輸出之間的關係。雖然沒有超越傳統機器學習基於特徵工程的演算法，但它確實非常接近。作者希望未來能TCN應用在其他更大數據集上，來驗證他的猜想。
