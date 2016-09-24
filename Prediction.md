## Info
[Prediction.ipynb](https://github.com/Sshanu/ml_HR/blob/master/Predction.ipynb) is used for making predictions for only characters. 
![](https://github.com/Sshanu/ml_HR/blob/gh-pages/ml_HR.jpg)
## Procedure
* To load the already trained neural network.
```
model=torch.load('model.net')
```
* To load image of type .jpg
```
original=image.load('a.jpg',3,'byte')
scaled=image.scale(original,20,20):double()
```
* Prediction Algorithm
```
prediction = model:forward(scaled)
confidences, indices = torch.sort(prediction, true)  
alpha=48
beta=65
gamma=indices[1]
if gamma < 11 then
    print(string.char(alpha+gamma-1))
else
    beta=beta+gamma-11
    print(string.char(beta))
end
```
* Displaying image After passing through neural networks
```
for i=1,6 do   
    filteroutput = model.modules[i].output
    img = torch.Tensor(6,50,50)
    for j=1,6 do
        img[j] = image.scale(filteroutput[j],50,50)
    end
    itorch.image(img)
end
```

