# ANN Explained the Interview Way

Running example: predicting the price of a house in Pune.

**Full flow in one line:**
Input -> Weighted sum -> Activation -> Output -> Loss -> Backpropagation -> Update weights -> Repeat

---

## 1. Basics

**Q1. What is an ANN?**
An Artificial Neural Network is a model made of connected neurons. It learns patterns from data. We give it house details and correct prices, and it learns how to predict the price.

**Q2. How is it different from normal programming?**
- Normal programming: we write the rules.
- ANN: we give data and answers, and the model learns the rules.

**Q3. What are the layers in an ANN?**
- **Input layer:** receives the data (area, BHK, age).
- **Hidden layers:** learn the patterns.
- **Output layer:** gives the answer (price).

**Diagram: The network**

```text
 INPUT LAYER        HIDDEN LAYER 1      HIDDEN LAYER 2      OUTPUT LAYER
                         (H1)                (H2)

 [  area   ]        [ Neuron 1  ]       [ Neuron 1  ]
 [  bhk    ]        [ Neuron 2  ]       [ Neuron 2  ]
 [  age    ]  ===>  [ Neuron 3  ]  ===> [ Neuron 3  ]  ===>  [ price ]
 [  ...    ]        [    ...    ]       [    ...    ]
 [ parking ]        [ Neuron 64 ]       [ Neuron 32 ]

 15 inputs           64 neurons          32 neurons          1 output
```

- **Column** = one layer (H1 is hidden layer 1, H2 is hidden layer 2).
- **Box inside a column** = one neuron.
- **===>** means every item on the left connects to every neuron on the right.

**Q4. What is a neuron?**
A small unit that does two things:
1. Multiplies inputs by weights, adds them, and adds a bias.
2. Passes the result through an activation function (usually in hidden layers).

**Diagram: Inside one neuron**

```text
   x1 ---( w1 )---.
                   \      +------------------+      +------------+
   x2 ---( w2 )-----+---> |  SUM (wx) + bias | ---> | ACTIVATION | ---> output
                   /      +------------------+      +------------+
   x3 ---( w3 )---'
```

**Q5. What are weights and bias?**
- **Weight:** how important an input is.
- **Bias:** an extra number that shifts the output up or down.

```
output = (x1 * w1) + (x2 * w2) + bias
```

Example: area = 10, age = 2, w1 = 5, w2 = -1, bias = 3
output = (10 * 5) + (2 * -1) + 3 = **51**

---

## 2. Activation Functions

**Q6. Why do we need an activation function?**
Without it, many layers behave like one straight line formula. Activation helps the model learn curved and complex patterns.

**Q7. Which activation functions should I know?**

| Function | What it does | Where we use it |
|---|---|---|
| ReLU | Negative becomes 0, positive stays same | Hidden layers |
| Sigmoid | Gives a value between 0 and 1 | Binary classification output |
| Softmax | Gives probabilities that add to 1 | Multi-class output |
| Tanh | Gives a value between -1 and 1 | Some hidden layers, RNNs |
| None (linear) | Value stays as it is | Regression output |

**Diagram: Activation shapes**

```text
      ReLU                  Sigmoid                 Tanh

   out |      /          1 |        .----        1 |        .----
       |     /             |      /                |      /
       |    /          0.5 |    /                0 |----/------
     0 |___/               |  /                    |  /
       +---------- in    0 |-'-------- in       -1 |-'--------- in
```

**Q8. Why no activation in the output layer of our house price model?**
Price can be any number. An activation like Sigmoid would limit it between 0 and 1.

---

## 3. How an ANN Learns

**Q9. What is forward propagation?**
Data moves from input to output and the model makes a prediction.

**Q10. What is a loss function?**
It tells how wrong the prediction is. Lower loss is better.

| Problem | Example | Loss |
|---|---|---|
| Regression | House price | MSE or MAE |
| Binary classification | Spam or not | Binary Cross Entropy |
| Multi-class classification | Cat, dog, horse | Cross Entropy |

**Q11. What is backpropagation?**
It finds how much each weight contributed to the mistake. It moves backward from output to input using the chain rule.

**Q12. What is a gradient?**
It tells the direction and speed at which the loss changes when a weight changes.

**Q13. What is gradient descent?**
We change the weights step by step to reduce the loss.

```
new weight = old weight - (learning rate * gradient)
```

Think of walking down a hill in fog. You feel the slope and take a small step downward.

**Diagram: Gradient descent**

```text
   loss
    |  *                                   *
    |    *  start                        *
    |      o                           *
    |        o  step 1               *
    |          o  step 2           *
    |             o             *
    |                o  o  *  *      <- lowest loss (goal)
    +------------------------------------------- weight
```

**Q14. What is the difference between backpropagation and gradient descent?**
- Backpropagation **calculates** the gradients.
- Gradient descent **uses** them to update the weights.

**Diagram: The learning cycle**

```text
          +---------------------------------------------+
          |                                             |
          v                                             |
     [ Input X ] --> [ Model ] --> [ Prediction ]       |
                        ^               |               |
                        |               v               |
                        |        [ Loss ] <-- [ Actual y ]
                        |               |               |
                        |               v               |
                  [ Optimizer ] <-- [ Backpropagation ] |
                        |                               |
                        +-------------------------------+
                                  repeat
```

**Q15. What is the learning rate?**
The size of each step.
- Too high: the model jumps around and may not learn.
- Too low: the model learns very slowly.

**Q16. What is an optimizer?**
The method that updates the weights. Common ones are SGD and Adam. Adam adjusts the step size for each weight and is a good first choice.

---

## 4. Training Terms

**Q17. What are epoch, batch and iteration?**
- **Epoch:** one full round over the training data.
- **Batch:** a small group of rows.
- **Iteration:** one weight update using one batch.

Example: 4000 rows with batch size 64 gives 63 iterations in one epoch.

**Diagram: Epoch and batch**

```text
   Training data: 4000 rows
   |-------------------------------------------------------|

   One epoch = all batches
   [ 64 ][ 64 ][ 64 ][ 64 ] ........ [ 64 ][ 32 ]
     |     |                                   |
   update update                             update     = 63 iterations
```

**Q18. Why do we scale the data?**
Area is in thousands and parking is 0 to 2. Scaling brings them to a similar range, so training is faster and more stable.

**Q19. What is data leakage?**
When test data information enters training. So we `fit` the scaler only on train data.

**Q20. What are train, validation and test data?**
- **Train:** to learn.
- **Validation:** to tune settings.
- **Test:** for the final check.

---

## 5. Common Problems

**Diagram: Data split without leakage**

```text
                    [ Full data ]
                          |
          +---------------+---------------+
          |               |               |
      [ Train ]     [ Validation ]     [ Test ]
          |               |               |
    fit + transform   transform       transform
          |               |               |
        learn            tune        final check
```

**Q21. What is overfitting?**
The model does well on train data but badly on new data. It is like memorising answers.

**Q22. What is underfitting?**
The model does badly on both train and new data. It has not learned enough.

**Diagram: Underfit, good fit, overfit (o = data, line = model)**

```text
     Underfitting              Good fit                Overfitting

   |          o   o        |          o _.-o       |          o   o
   |      o     ___---     |      o  .-'           |      o  /\  /
   |   o  ___---           |   o .-'               |   o /\ /  \/
   |  __---  o             |  .-' o                |  /\/  o
   | -- o                  | / o                   | / o
   +-------------          +-------------          +-------------
   Too simple              Learns pattern          Memorises points
```

**Q23. How do we reduce overfitting?**
- Get more data.
- Use a smaller model.
- **Dropout:** switch off some neurons randomly during training.
- **Early stopping:** stop when validation loss stops improving.
- **Weight decay:** keep the weights small.

**Q24. What is the vanishing gradient problem?**
Gradients become very small in early layers, so those layers learn very slowly. ReLU helps reduce this.

**Q25. What is the difference between a parameter and a hyperparameter?**
- **Parameter:** learned by the model (weights, bias).
- **Hyperparameter:** chosen by us (learning rate, epochs, batch size, number of layers).

---

## 6. PyTorch Questions

**Q26. What is a tensor?**
A table of numbers, like a NumPy array, that can also run on a GPU and track gradients.

**Q27. What are the steps in a PyTorch training loop?**

```python
y_pred = model(X_batch)          # predict
loss = loss_fn(y_pred, y_batch)  # find the mistake
optimizer.zero_grad()            # clear old gradients
loss.backward()                  # calculate gradients
optimizer.step()                 # update weights
```

**Diagram: From CSV to prediction**

```text
   CSV --> DataFrame --> Encode --> Split --> Scale --> Tensor
                                                          |
                                                          v
   Price <-- Inverse scale <-- Model <-- Batches <-- DataLoader
```

**Q28. Why do we call `zero_grad()`?**
PyTorch adds new gradients to old ones by default. We clear them before the next calculation.

**Q29. What is the difference between `model.eval()` and `torch.no_grad()`?**
- `model.eval()` changes the behaviour of layers like Dropout and BatchNorm.
- `torch.no_grad()` stops gradient tracking and saves memory.

**Q30. How do we check a regression model?**
- **MAE:** average mistake in the same unit as price.
- **RMSE:** like MAE but punishes big mistakes more.
- **R2:** how much of the price variation the model explains. Closer to 1 is better.

---

## 7. 60 Second Interview Answer

**Q. Explain how an ANN works.**

"An ANN has an input layer, hidden layers and an output layer. Each neuron takes a weighted sum of its inputs, adds a bias and applies an activation function. Data goes forward to make a prediction. A loss function measures the mistake. Backpropagation calculates the gradient for each weight, and an optimizer updates the weights. We repeat this for many epochs until the loss is low, then test the model on unseen data."

---

## 8. Quick Practice for Students

1. Why is ReLU used in hidden layers?
2. What happens if the learning rate is too high?
3. Train loss is low but test loss is high. What is the problem?
4. Calculate the output: x = 4, w = 3, bias = -2, activation = ReLU.
5. Why do we not use Sigmoid for house price output?
