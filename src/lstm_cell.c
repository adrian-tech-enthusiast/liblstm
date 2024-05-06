#include <stdio.h>
#include <stdlib.h>
#include <activation.h>
#include "../include/lstm.h"
#include "lstm_cell_timestamp.h"
#include "lstm_cell_compute.h"

/**
 * {@inheritdoc}
 */
struct LSTMCell *lstm_cell_create(int units, int input_size, int hidden_size) {
  // Validate params.
  if (units <= 0 || input_size <= 0 || hidden_size <= 0) {
    return NULL;
  }
  // Allocate Cell memory.
  size_t cell_size = sizeof(struct LSTMCell);
  struct LSTMCell *cell = (struct LSTMCell *)malloc(cell_size);
  if (cell == NULL) {
    return NULL;
  }
  // Init LSTM cell properties.
  cell->units = units;
  cell->input_size = input_size;
  cell->hidden_size = hidden_size;
  // Calculate the memory size for the weight matrix and bias vector.
  int matrix_rows = cell->input_size;
  int matrix_columns = cell->input_size + cell->hidden_size;
  int vector_capacity = cell->input_size;
  // Initialize weights and biases.
  // 1. Forget Gate.
  cell->w_f = matrix_create(matrix_rows, matrix_columns);
  cell->b_f = vector_create(vector_capacity);
  if (cell->w_f == NULL || cell->b_f == NULL) {
    lstm_cell_destroy(cell);
    return NULL;
  }
  // 2. Input Gate.
  cell->w_i = matrix_create(matrix_rows, matrix_columns);
  cell->b_i = vector_create(vector_capacity);
  if (cell->w_i == NULL || cell->b_i == NULL) {
    lstm_cell_destroy(cell);
    return NULL;
  }
  // 3. Candidate Gate.
  cell->w_c = matrix_create(matrix_rows, matrix_columns);
  cell->b_c = vector_create(vector_capacity);
  if (cell->w_c == NULL || cell->b_c == NULL) {
    lstm_cell_destroy(cell);
    return NULL;
  }
  // 4. Output Gate.
  cell->w_o = matrix_create(matrix_rows, matrix_columns);
  cell->b_o = vector_create(vector_capacity);
  if (cell->w_o == NULL || cell->b_o == NULL) {
    lstm_cell_destroy(cell);
    return NULL;
  }
  // The initial weights and bias will be zero by default.
  lstm_cell_init_values(cell, 0);
  // Return the LSTM cell object.
  return cell;
}

/**
 * {@inheritdoc}
 */
void lstm_cell_destroy(struct LSTMCell *cell) {
  if (cell == NULL) {
    // Uninitialized Cell object.
    return;
  }
  // Releases memory for weights and biases.
  // 1. Forget Gate.
  if (cell->w_f != NULL) {
    matrix_destroy(cell->w_f);
    cell->w_f = NULL;
  }
  if (cell->b_f != NULL) {
    vector_destroy(cell->b_f);
    cell->b_f = NULL;
  }
  // 2. Input Gate.
  if (cell->w_i != NULL) {
    matrix_destroy(cell->w_i);
    cell->w_i = NULL;
  }
  if (cell->b_i != NULL) {
    vector_destroy(cell->b_i);
    cell->b_i = NULL;
  }
  // 3. Candidate Gate.
  if (cell->w_c != NULL) {
    matrix_destroy(cell->w_c);
    cell->w_c = NULL;
  }
  if (cell->b_c != NULL) {
    vector_destroy(cell->b_c);
    cell->b_c = NULL;
  }
  // 4. Output Gate.
  if (cell->w_o != NULL) {
    matrix_destroy(cell->w_o);
    cell->w_o = NULL;
  }
  if (cell->b_o != NULL) {
    vector_destroy(cell->b_o);
    cell->b_o = NULL;
  }
  // Release memory for timestamps.
  lstm_cell_timestamps_destroy(cell);
  // Releases the specified block of memory booked for the base cell.
  free(cell);
  cell = NULL;
}

/**
 * {@inheritdoc}
 */
int lstm_cell_init(struct LSTMCell *cell, struct vector *in_h, struct vector *in_c) {
  if (lstm_cell_timestamps_init(cell) == 0) {
    return 0;
  }
  struct LSTMCellTimestamp *timestamp = lstm_cell_timestamps_current(cell);
  if (timestamp == NULL) {
    return 0;
  }
  lstm_cell_timestamp_set_input_states(timestamp, in_h, in_c);
  return 1;
}

/**
 * {@inheritdoc}
 */
int lstm_cell_forward(struct LSTMCell *cell, struct vector *input) {
  struct LSTMCellTimestamp *timestamp = lstm_cell_timestamps_current(cell);
  if (timestamp == NULL) {
    return 0;
  }
  // Get the cell input states values.
  struct vector *h_prev = timestamp->in_h;
  struct vector *c_prev = timestamp->in_c;
  // Concatenate input and previous hidden state.
  struct vector *concat = vector_concatenate(input, h_prev);
  // Compute Forget Gate: f = sigmoid(Wf * [xt, at-1] + bf). Wᵥ
  struct vector *f = lstm_cell_compute_gate(cell->w_f, concat, cell->b_f, &isigmoidl);
  // Compute Input Gate:  i = sigmoid(Wi * [xt, at-1] + bi).
  struct vector *i = lstm_cell_compute_gate(cell->w_i, concat, cell->b_i, &isigmoidl);
  // Compute Candidate Gate: c = tanh(Wc * [xt, at-1] + bc).
  struct vector *c = lstm_cell_compute_gate(cell->w_c, concat, cell->b_c, &itanhl);
  // Compute Output Gate: o = sigmoid(Wo x [xt, at-1] + bo).
  struct vector *o = lstm_cell_compute_gate(cell->w_o, concat, cell->b_o, &isigmoidl);
  // Cell State Update Mechanism: c_next = (f x c_prev) + (i x c).
  struct vector *c_next = lstm_cell_compute_cell_state(f, c_prev, i, c);
  // Hidden State Update Mechanism: h_next = o x tanh(c_next).
  struct vector *h_next = lstm_cell_compute_hidden_state(o, c_next, &itanhl);
  // Get the cell output states values.
  lstm_cell_timestamp_set_output_states(timestamp, h_next, c_next);
  // Move the cell timestamp cursor forward.
  if (lstm_cell_timestamps_valid(cell) == 1) {
    lstm_cell_timestamps_next(cell);
    struct LSTMCellTimestamp *next_timestamp = lstm_cell_timestamps_current(cell);
    lstm_cell_timestamp_set_input_states(next_timestamp, h_next, c_next);
  }

  // Checks for failures.
  if (concat == NULL || f == NULL || i == NULL || c == NULL || o == NULL || c_next == NULL || h_next == NULL) {
    vector_destroy(f);
    vector_destroy(i);
    vector_destroy(c);
    vector_destroy(o);
    vector_destroy(c_next);
    vector_destroy(h_next);
    return 0;
  }
  // Release memory.
  vector_destroy(f);
  vector_destroy(i);
  vector_destroy(c);
  vector_destroy(o);
  // Return success response.
  return 1;
}

/**
 * {@inheritdoc}
 */
void lstm_cell_backward(struct LSTMCell *cell, const long double *input, const long double learning_rate) {
  // @todo: Complete this implementation.
}
