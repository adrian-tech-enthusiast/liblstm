#ifndef LSTM_CELL_H
#define LSTM_CELL_H

#include <matrixmath.h>

/**
 * LSTM Cell timestamp structure definition.
 *
 * Represents a timestamp in the LSTM cell computation, It stores the input and
 * output states and values of the LSTM cell at a specific time step.
 */
struct LSTMCellTimestamp {

  /**
   * The Unique identifier for the timestamp.
   */
  int id;

  /**
   * The input hidden state at the current timestamp.
   */
  struct vector *in_h;

  /**
   * The input cell state at the current timestamp.
   */
  struct vector *in_c;

  /**
   * The output hidden state at the current timestamp.
   */
  struct vector *out_h;

  /**
   * The output cell state at the next timestamp.
   */
  struct vector *out_c;

  /**
   * The output value of the LSTM cell at the current timestamp.
   */
  struct vector *output;

  /**
   * The cache for the Forget Gate.
   */
  struct vector *cache_f;

  /**
   * The cache for the Input Gate.
   */
  struct vector *cache_i;

  /**
   * The cache for the Candidate Gate.
   */
  struct vector *cache_c;

  /**
   * The cache for the Output Gate.
   */
  struct vector *cache_o;

  /**
   * The cache for the input and previous hidden state.
   */
  struct vector *cache_x;
};

/**
 * LSTM Cell Trainable Parameters structure definition.
 *
 * This struct contains the trainable parameters used in training an LSTM cell.
 * These parameters are updated during the training process to minimize the
 * error between the network's predictions and the actual targets.
 */
struct LSTMCellTrainableParams {

  /**
   * The weights for the forget gate.
   */
  struct matrix *w_f;

  /**
   * The bias for the forget gate.
   */
  struct vector *b_f;

  /**
   * The weights for the input gate.
   */
  struct matrix *w_i;

  /**
   * The bias for the input gate.
   */
  struct vector *b_i;

  /**
   * The weights for the candidate gate.
   */
  struct matrix *w_c;

  /**
   * The bias for the candidate gate.
   */
  struct vector *b_c;

  /**
   * The weights for the output gate.
   */
  struct matrix *w_o;

  /**
   * The bias for the output gate.
   */
  struct vector *b_o;

  /**
   * The weights for the cell output.
   */
  struct matrix *w_y;

  /**
   * The bias for the cell output.
   */
  struct vector *b_y;
};

/**
 * LSTM Cell structure definition.
 *
 * Represents an LSTM (Long Short-Term Memory) cell, including its architecture
 * (input size, hidden size, gate weights and biases), and operational state
 * (timestamps).
 */
struct LSTMCell {

  /**
   * The number of units, or time steps, is the number of times the cell will
   * unfold/unroll through time.
   */
  int units;

  /**
   * The size of input vector.
   */
  int input_size;

  /**
   * The size of output vector.
   */
  int output_size;

  /**
   * The size of the states (hidden state and cell state).
   * This size is shared between both states.
   */
  int states_size;

  /**
   * The current position in the timestamps array.
   */
  int offset;

  /**
   * The rate at which the model updates its parameters.
   */
  long double learning_rate;

  /**
   * The minimum possible value for weights and biases during training.
   */
  long double min;

  /**
   * The maximum possible value for weights and biases during training.
   */
  long double max;

  /**
   * The cell timestamps used to unfold(walk) the LSTM cell through time.
   */
  struct LSTMCellTrainableParams *params;

  /**
   * The cell timestamps used to unfold(walk) the LSTM cell through time.
   */
  struct LSTMCellTimestamp **timestamps;
};

/**
 * Structure to hold the result of LSTM cell training.
 *
 * Contains metrics that evaluate the performance of the LSTM cell after training.
 */
struct LSTMCellTrainingResult {

  /**
   * The loss value after training.
   *
   * Typically, a common loss function such as cross-entropy is used for
   * classification tasks. The loss function computes the cross-entropy loss
   * for each time step, and the final loss is averaged over the sequence length.
   */
  long double loss;

  /**
   * The perplexity after training.
   *
   * Perplexity is the exponential of the averaged loss, indicating how well
   * the probability model predicts a sample.
   */
  long double perplexity;

  /**
   * The accuracy after training.
   *
   * Measures how often the model's predictions match the actual labels.
   * It is computed by comparing the model's predictions with the target values.
   */
  long double accuracy;
};

/**
 * Create a new LSTM cell object.
 *
 * @param int units
 *   The number of units, or time steps.
 * @param int input_size
 *   The vector/array size for the input.
 * @param int output_size
 *   The vector/array size for the output.
 * @param int states_size
 *   The vector/array size for both the hidden state and cell state.
 * @param long double learning_rate
 *   The learning rate.
 *
 * @return struct LSTMCell*
 *   The pointer to the LSTMCell object, otherwise NULL.
 */
struct LSTMCell *lstm_cell_create(int units, int input_size, int output_size, int states_size, long double learning_rate);

/**
 * Destroys an LSTM cell, freeing all allocated memory.
 *
 * @param struct LSTMCell* cell
 *   The cell to be destroy.
 */
void lstm_cell_destroy(struct LSTMCell *cell);

/**
 * Set initial LSTM cell state values.
 *
 * @param struct LSTMCell* cell
 *   The cell with the state values at the current timestamp.
 *
 * @return int
 *   Returns 0 if the initialization operation succeeded, otherwise 1.
 */
int lstm_cell_init(struct LSTMCell *cell);

/**
 * Reset LSTM cell states to prevent using outdated information.
 *
 * This function clears the hidden and cell states, initializing them to zeros.
 * To prevent the network from using information it shouldn’t have, the network's
 * memory must be wiped before each forward propagation.
 *
 * This is analogous to taking flashcards from a student before asking a question:
 * you remove the written answer but not their preexisting knowledge.
 * In the same way, wiping the network's memory prevents it from cheating but not
 * from learning.
 *
 * This memory wiping is done in the reset function. At the same time, we also initialize
 * the hidden_states and cell_states dictionaries with blank entries.
 * The network will still need hidden and cell states when it first starts, even though
 * there is not information to recall from the past.
 * Therefore, we initialize the two memory cells with zeros.
 *
 * @param struct LSTMCell *cell
 *   The LSTM cell whose states will be reset.
 *
 * @return int
 *   Returns 0 if the reset operation succeeded, otherwise 1.
 */
int lstm_cell_reset(struct LSTMCell *cell);

/**
 * LSTM Cell forward pass (How information travels through an LSTM).
 *
 * @param struct LSTMCell *cell
 *   The cell with the state values at the current timestamp.
 * @param struct vector **inputs
 *   The inputs used during training.
 *
 * @return int
 *   Returns 0 if the forward operation succeeded, otherwise 1.
 */
int lstm_cell_forward(struct LSTMCell *cell, struct vector **inputs);

/**
 * LSTM Cell backward pass (How gradient information travels backwards through the LSTM).
 *
 * The goal with backpropagation is to update each of the weights and bias in the network
 * so that they cause the actual output to be closer the target output, thereby minimizing
 * the error for each output neuron and the network as a whole.
 *
 * @param struct LSTMCell* cell
 *   The cell with the state values at the current timestamp.
 * @param struct vector **inputs
 *   The inputs used during training.
 * @param struct vector **outputs
 *   The expected outputs.
 *
 * @return struct LSTMCellTrainableParams*
 *   The gradients of the trainable parameters; otherwise NULL.
 */
struct LSTMCellTrainableParams *lstm_cell_backward(struct LSTMCell *cell, struct vector **inputs, struct vector **outputs);

/**
 * Applies the computed gradients to update the LSTM cell's weights and biases.
 *
 * @param struct LSTMCell *cell
 *   The cell object.
 * @param truct LSTMCellTrainableParams *gradients
 *   The computed gradients during the backward pass.
 */
void lstm_cell_update_trainable_params(struct LSTMCell *cell, struct LSTMCellTrainableParams *gradients);

/**
 * Train an LSTM cell.
 *
 * The training process of the cell can be summarized in the following steps:
 * 0. Resetting the cell states.
 * 1. Initialize Trainable Parameters.
 * 2. Forward Propagation.
 * 3. Calculate Loss, Perplexity, and Accuracy.
 * 4. Backward Propagation.
 * 5. Update the Trainable Parameters.
 *
 * @param struct LSTMCell *cell
 *   The LSTM cell to be trained.
 * @param struct vector **inputs
 *   The array of input vectors for training.
 * @param struct vector **outputs
 *   The array of expected output vectors for training.
 *
 * @return struct LSTMCellTrainingResult*
 *   Pointer to the LSTM Cell training result; otherwise NULL.
 */
struct LSTMCellTrainingResult *lstm_cell_train(struct LSTMCell *cell, struct vector **inputs, struct vector **outputs);

/**
 * Free the memory associated with an LSTM cell training result object.
 *
 * @param struct LSTMCellTrainingResult *training_result
 *   The object to be destroyed.
 */
void lstm_cell_training_result_destroy(struct LSTMCellTrainingResult *training_result);

/**
 * Prints the LSTM cell training result in a fixed format, updating the console output.
 *
 * @param struct LSTMCellTrainingResult *training_result
 *   The training result to be printed.
 */
void lstm_cell_training_result_print(struct LSTMCellTrainingResult *training_result);

#endif // LSTM_CELL_H

#ifndef LSTM_CELL_PRINT_H
#define LSTM_CELL_PRINT_H

/**
 * Prints the internal state and structure of an LSTM cell.
 *
 * @param struct LSTMCell* cell
 *   The LSTM Cell object to print.
 */
void lstm_cell_print(struct LSTMCell *cell);

#endif // LSTM_CELL_PRINT_H

#ifndef LSTM_SERIALIZATION_H
#define LSTM_SERIALIZATION_H

/**
 * Generates a string representation of the given LSTM cell object.
 *
 * @param struct LSTMCell* cell
 *   The LSTM cell object to serialize.
 *
 * @return char*
 *   Returns a string containing a representation of the LSTM cell object.
 */
char *lstm_serialize(struct LSTMCell *cell);

/**
 * Creates a LSTM cell object object from the given serialized data string.
 *
 * @param char* data
 *   The serialized string.
 *
 * @return struct LSTMCell*
 *   The unserialize LSTM cell object object is returned, otherwise NULL.
 */
struct LSTMCell *lstm_unserialize(char *data);

#endif

#ifndef LSTM_FILE_H
#define LSTM_FILE_H

/**
 * Opens an LSTM cell object from the provided file path.
 *
 * This function reads the file specified by the filepath and creates
 * an LSTMCell object from its content.
 *
 * @param const char* filepath
 *   The filepath containing the LSTM cell object content.
 *
 * @return struct LSTMCell*
 *   A pointer to the LSTMCell object if successful, otherwise NULL.
 */
struct LSTMCell *lstm_file_open(const char *filepath);

/**
 * Saves an LSTM cell object to the provided file path.
 *
 * This function writes the content of the provided LSTMCell object
 * to the file specified by the filepath.
 *
 * @param struct LSTMCell *cell
 *   The LSTM cell object to save.
 * @param const char* filepath
 *   The filepath where the LSTM cell object content will be saved.
 *
 * @return int
 *   Returns 0 if the LSTM cell object was saved successfully, otherwise 1.
 */
int lstm_file_save(struct LSTMCell *cell, const char *filepath);

#endif // LSTM_FILE_H
