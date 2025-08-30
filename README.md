### Implementation of some machine learning models

#### Table of Contents

- [Decision Tree Classifier](#decision-tree-classifier-treeclf)
  - [Tree Parameters](#tree-parameters)
  - [Tree Usage Example](#tree-usage-example)
- [Deep Q-Network](#deep-q-network-dqn)
  - [Environment](#environment)
  - [CLI Parameters](#cli-parameters)
  - [DQN Usage Example](#dqn-usage-example)
  - [Gameplay Example](#gameplay-example)

#### Decision Tree Classifier (`TreeCLF`)

This repository includes a custom implementation of a Decision Tree Classifier (`TreeCLF`) from scratch. The implementation is designed to mimic the behavior of scikit-learn's `DecisionTreeClassifier` while providing flexibility for educational purposes.

##### Tree Parameters:

- `max_depth` (int, optional): The maximum depth of the tree. If `None`, the tree will grow until all leaves are pure or contain fewer than `min_samples_split` samples.
- `min_samples_split` (int, optional): The minimum number of samples required to split an internal node. Default is `2`.

##### Tree Usage Example:

```python
from DTreeCLF import TreeCLF
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd

# Load dataset
data = pd.read_csv('datasets/iris.csv')
X = data.drop(['Species', 'Id'], axis=1).to_numpy()
y = data.Species.to_numpy()

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

# Train custom decision tree
dtree = TreeCLF(min_samples_split=2, max_depth=5)
dtree.fit(X_train, y_train)

# Evaluate
accuracy = accuracy_score(y_test, dtree.predict(X_test))
print(f"Custom Decision Tree Accuracy: {accuracy}")
```

#### Deep Q-Network (`DQN`)

This repository includes an implementation of a Deep Q-Network (`DQN`) for reinforcement learning tasks. The implementation is designed to work with environments from OpenAI's Gym library.

##### Environment:

- `ALE/Breakout-v5`: A classic Atari game where the agent learns to control a paddle to bounce a ball and break bricks.

##### CLI Parameters:

The `DQN` implementation comes with a CLI for training, evaluating, and recording the agent's performance.

1. **Training**:

    - `--save_state_dict_dir` (str, optional): Directory to save the model state dictionary. Defaults to `"./"`.
    - `--init_state_dict_with` (str, optional): Path to initialize the model with a pre-trained state dictionary. Defaults to `""`.
    - `--init_epsilon` (float, optional): Initial epsilon value for exploration. Defaults to `1.0`.
    - `--is_enough_ram_check` (flag, optional): Whether to check for sufficient RAM before training. Defaults to `True`.

2. **Evaluating**

    - `--path_to_state_dict` (str, required): Path to the saved model state dictionary. Defaults to `""` (train from scratch).
    - `--record_video` (flag, optional): Whether to record gameplay videos. Defaults to `False`.

##### DQN Usage Example:

1. **Train the DQN agent**:

    ```bash
    python dqn.py --init_state_dict_with="last_state_dict.pt"
    ```

2. **Evaluate the DQN agent**:

    ```bash
    python dqn.py --path_to_state_dict="./last_state_dict.pt"
    ```

3. **Record the agent's performance as a video**:

    ```bash
    python dqn.py --path_to_state_dict="./last_state_dict.pt" --record_video=True
    ```

##### Gameplay Example:

Link to state dict: [last_state_dict_15.4.pt](https://drive.google.com/file/d/1FKfTo8ZudIJPtAxY5GPzvq8xSa5uOZk0/view?usp=sharing)

<p align='center'>
    <img src="readme/final.gif", width="360">
</p>