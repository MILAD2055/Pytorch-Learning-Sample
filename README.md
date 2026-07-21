# Pytorch-Learning-Sample

| No. | Step | Very simple meaning |
| ---: | --- | --- |
| 1 | Import tools | First, we prepare the tools we need. |
| 2 | Create data `X` | We create the features; for example, 100 samples, each sample with 5 features. |
| 3 | Create correct answers `y` | For each sample, we need to have the correct answer. |
| 4 | Split the data | We split the data into training data and test/validation data. |
| 5 | Create `Dataset` | We put `X` and `y` together. |
| 6 | Create `DataLoader` | We divide the data into small batches. |
| 7 | Create the model | We create the computer’s small brain. |
| 8 | Create the Loss | We create a tool to measure the mistake. |
| 9 | Create the Optimizer | We create a tool to improve the model. |
| 10 | Start `epoch` | We train the model on all the data several times. |
| 11 | Get one `batch` | Each time, we give only one small group of data to the model. |
| 12 | Run the model | The model makes a guess using `X_batch`. |
| 13 | Calculate the error | We compare the model’s guess with the correct answer. |
| 14 | Clear old corrections | With `zero_grad`, we clear the previous correction memory. |
| 15 | Calculate the correction path | With `backward`, we find how the model should improve. |
| 16 | Update the model | With `step`, we make the model one step better. |
| 17 | Test / Validation | We test the model with data it has not seen before. |
| 18 | New prediction | We give the model a new sample and get an answer. |
Finish

