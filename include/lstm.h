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
   * The size of hidden state vector.
   */
  int hidden_size;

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
   * The cell timestamps used to unfold(walk) the LSTM cell through time.
   */
  struct LSTMCellTimestamp **timestamps;

  /**
   * The current position in the timestamps array.
   */
  int offset;
};

/**
 * Create a new LSTM cell object.
 *
 * @param int units
 *   The number of units, or time steps.
 * @param int input_size
 *   The vector/array size for the input.
 * @param int hidden_size
 *   The vector/array size for the hidden state.
 *
 * @return struct LSTMCell*
 *   The pointer to the LSTMCell object, otherwise NULL.
 */
struct LSTMCell *lstm_cell_create(int units, int input_size, int hidden_size);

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
 * @param struct vector *in_h
 *   The initial hidden state for the LSTM cell(Input hidden state).
 * @param struct vector *in_c
 *   The initial cell state for the LSTM cell(Input cell state).
 *
 * @return int
 *   Returns 1 if the init operation succeeded, otherwise 0.
 */
int lstm_cell_init(struct LSTMCell *cell, struct vector *in_h, struct vector *in_c);

/**
 * LSTM Cell forward pass (How information travels through an LSTM).
 *
 * @param struct LSTMCell* cell
 *   The cell with the state values at the current timestamp.
 * @param struct vector *input
 *   The cell input at the current timestamp.
 *
 * @return int
 *   Returns 1 if the forward operation succeeded, otherwise 0.
 */
int lstm_cell_forward(struct LSTMCell *cell, struct vector *input);

/**
 * LSTM Cell backward pass (How gradient information travels backwards through the LSTM).
 *
 * The goal with backpropagation is to update each of the weights and bias in the network
 * so that they cause the actual output to be closer the target output, thereby minimizing
 * the error for each output neuron and the network as a whole.
 *
 * @param struct LSTMCell* cell
 *   The cell with the state values at the current timestamp.
 * @param const long double *input
 *   The cell input at the current timestamp.
 * @param const long double learning_rate
 *   The learning rate.
 */
void lstm_cell_backward(struct LSTMCell *cell, const long double *input, const long double learning_rate);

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