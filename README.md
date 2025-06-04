This repository organizes algorithms into separate folders, each with the same architecture. This structure is designed to enable a plug-and-play approach for each algorithm. Each folder contains:

* **`game_master.py`**: Defines a class that serves as the main Tetris engine. It manages the game state, calculates scores, and provides functionality to simulate multiple turns—allowing the evaluation of different game scenarios and strategies.

* **`turn_decision_<algorithm>.py`**: Implements a function that runs the algorithm’s logic for a single turn (i.e., it is designed to be invoked from scratch on each game state). It returns the chosen action set according to that algorithm’s strategy.

* **`run_pipeline.py`**: Instantiates the game master, starts the game loop, and calls the turn decision function each time a new piece appears—running a full game with the specified configuration. Use this script to execute a complete game session.

* **`replay_turn.py`**: Loads a previously computed turn and visualizes how the board evolves over that turn. Originally created for debugging, it’s also useful for observing in detail how the algorithm evaluates different placements in real time.

* **`replay_game.py`**: Replays an entire, already computed game from start to finish—showing only the final decisions taken on each turn. Use this to review overall strategy and key moments after a run has finished.

* **`run_gridsearch.py`**: Acts as a wrapper that calls `run_pipeline.py` multiple times with different configurations stored in `grid_search.yml`. It outputs a CSV file summarizing results for each configuration (e.g., final score, lines cleared, runtime).
