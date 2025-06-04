This repository contains a folder per each algorithm tested with the same architecture. This schema was followed to follow a plug and play for each algorithm easily. Each one contains a;

* game master.py : Contains a class Acts as the main engine of tetris. Calculates scores, keeps the game state, allows to simulate a turn multiple times, etc...
* turn_decition_xxx.py: a function that Runs the algotihm logic (per turn, as it is designed to be runned from scratch for each game state)

* run_pipeline.py: Calls the game master object + game loop + turn_decition function to run a full game with an specific configuration. This is the file you need to call
                    to run a game!

* replay_turn.py: Allows to visualiza a replay of a turn evolution already computed. This was done for debugging but it is also quite interesting seeing how the algorithm evolves.
* replay_game.py : Replays and entire, already loaded, game from start to end just just the final decitions taken

* run_gridsearch.py: Is a wrapper that calls multipletimes run_pipeline with different configurations (stored in grid_Seach.yml) and outputs a csv files with the results.