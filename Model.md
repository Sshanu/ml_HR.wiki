## Info
Our model consists of 

```
model = nn.Sequential()
model:add(nn.SpatialConvolution(3,6,5,5))
model:add(nn.SpatialMaxPooling(2,2,2,2))
model:add(nn.ReLU())
model:add(nn.SpatialConvolution(6,16,5,5))
model:add(nn.SpatialMaxPooling(2,2,2,2))
model:add(nn.ReLU())
model:add(nn.View(16*2*2))
model:add(nn.Linear(16*2*2,120))
model:add(nn.ReLU())
model:add(nn.Linear(120,80))
model:add(nn.ReLU())
model:add(nn.Linear(80,36))
model:add(nn.LogSoftMax())
```
## Training
We have train our model upto 100 iterations.
## [Spatial Convolution](https://github.com/torch/nn/blob/master/doc/convolution.md#nn.SpatialConvolution)
```
module = nn.SpatialConvolution(nInputPlane, nOutputPlane, kW, kH, [dW], [dH], [padW], [padH])
```
* `kW`: The kernel width of the convolution
* `kW`: The kernel height of the convolution
