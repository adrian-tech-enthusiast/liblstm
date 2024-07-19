#include <stdio.h>
#include <stdlib.h>
#include <activation.h>
#include "../include/lstm.h"
#include "lstm_cell_timestamp.h"
#include "lstm_cell_trainable_params.h"
#include "lstm_cell_compute.h"
#include "lstm_cell_training_result.h"

/**
 * {@inheritdoc}
 */
struct LSTMCell *lstm_cell_create(int units, int input_size, int output_size, int cell_state_size, int hidden_size, long double learning_rate) {
  // Validate params.
  if (units <= 0 || input_size <= 0 || output_size <= 0 || hidden_size <= 0) {
    return NULL;
  }
  // Allocate Cell memory.
  size_t cell_size = sizeof(struct LSTMCell);
  struct LSTMCell *cell = (struct LSTMCell *)malloc(cell_size);
  if (cell == NULL) {
    return NULL;
  }
  // Initialize LSTM cell properties.
  cell->units = units;
  cell->input_size = input_size;
  cell->output_size = output_size;
  cell->cell_state_size = cell_state_size;
  cell->hidden_size = hidden_size;
  cell->learning_rate = learning_rate;
  cell->timestamps = NULL;
  // The initial weights and bias will be zero by default.
  const long double default_value = 0;
  // Initialize trainable params(weights and biases).
  cell->params = lstm_cell_trainable_params_create(cell, default_value);
  // Checks for failures.
  if (cell->params == NULL) {
    lstm_cell_destroy(cell);
    return NULL;
  }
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
  // Release memory for trainable params.
  lstm_cell_trainable_params_destroy(cell->params);
  // Release memory for timestamps.
  lstm_cell_timestamps_destroy(cell);
  // Releases the specified block of memory booked for the base cell.
  free(cell);
  cell = NULL;
}

/**
 * {@inheritdoc}
 */
int lstm_cell_init(struct LSTMCell *cell, const struct vector *in_h, const struct vector *in_c) {
  if (lstm_cell_timestamps_init(cell) == 1) {
    return 1;
  }
  struct LSTMCellTimestamp *timestamp = lstm_cell_timestamps_current(cell);
  if (timestamp == NULL) {
    return 1;
  }
  timestamp->in_h = vector_clone((struct vector *) in_h);
  timestamp->in_c = vector_clone((struct vector *) in_c);
  return 0;
}

/**
 * {@inheritdoc}
 */
int lstm_cell_forward(struct LSTMCell *cell, struct vector *input) {
  struct LSTMCellTimestamp *timestamp = lstm_cell_timestamps_current(cell);
  if (timestamp == NULL) {
    return 1;
  }
  // Get the cell input states values.
  struct vector *h_prev = timestamp->in_h;
  struct vector *c_prev = timestamp->in_c;
  // Get the cell trainable parameters.
  struct LSTMCellTrainableParams *params = cell->params;
  // Concatenate input and previous hidden state.
  struct vector *concat = vector_concatenate(input, h_prev);
  // Compute Forget Gate: f = sigmoid(Wf * [xt, at-1] + bf). Wᵥ
  struct vector *f = lstm_cell_compute_gate(params->w_f, concat, params->b_f, &isigmoidl);
  // Compute Input Gate:  i = sigmoid(Wi * [xt, at-1] + bi).
  struct vector *i = lstm_cell_compute_gate(params->w_i, concat, params->b_i, &isigmoidl);
  // Compute Candidate Gate: c = tanh(Wc * [xt, at-1] + bc).
  struct vector *c = lstm_cell_compute_gate(params->w_c, concat, params->b_c, &itanhl);
  // Compute Output Gate: o = sigmoid(Wo x [xt, at-1] + bo).
  struct vector *o = lstm_cell_compute_gate(params->w_o, concat, params->b_o, &isigmoidl);
  // Cell State Update Mechanism: c_next = (f x c_prev) + (i x c).
  struct vector *c_next = lstm_cell_compute_cell_state(f, c_prev, i, c);
  // Hidden State Update Mechanism: h_next = o x tanh(c_next).
  struct vector *h_next = lstm_cell_compute_hidden_state(o, c_next, &itanhl);
  // Cell Output: y = Wy x h_next + by.
  struct vector *output = lstm_cell_compute_gate(params->w_y, h_next, params->b_y, &identityl);
  // Checks for failures.
  if (concat == NULL || f == NULL || i == NULL || c == NULL || o == NULL || c_next == NULL || h_next == NULL || output == NULL) {
    vector_destroy(f);
    vector_destroy(i);
    vector_destroy(c);
    vector_destroy(o);
    vector_destroy(c_next);
    vector_destroy(h_next);
    vector_destroy(output);
    vector_destroy(concat);
    return 1;
  }
  // Set the cell output, states and gate cache values.
  timestamp->out_h = h_next;
  timestamp->out_c = c_next;
  timestamp->output = output;
  timestamp->cache_f = f;
  timestamp->cache_i = i;
  timestamp->cache_c = c;
  timestamp->cache_o = o;
  timestamp->cache_x = concat;
  // Move the cell timestamp cursor forward.
  lstm_cell_timestamps_next(cell);
  struct LSTMCellTimestamp *next_timestamp = lstm_cell_timestamps_current(cell);
  if (next_timestamp != NULL) {
    next_timestamp->in_h = h_next;
    next_timestamp->in_c = c_next;
  }
  // Return success response.
  return 0;
}

/**
 * {@inheritdoc}
 */
struct LSTMCellTrainableParams *lstm_cell_backward(struct LSTMCell *cell, struct vector **inputs, struct vector **outputs) {
  // The Cell trainable parameters.
  struct LSTMCellTrainableParams *params = cell->params;
  // Initialize the gradients of the trainable parameters.
  struct LSTMCellTrainableParams *gradients = lstm_cell_trainable_params_create(cell, 0);
  // Iterate through the cell timestamps in reverse order and calculate the gradient at each timestamp.
  lstm_cell_timestamps_end(cell);
  struct LSTMCellTimestamp *timestamp = lstm_cell_timestamps_current(cell);
  // Calculate and accumulate gradients.
  while (timestamp != NULL) {
    struct vector *expected_output = outputs[timestamp->id];
    // Calculate gradient for the cell output weights.
    struct matrix *wy = lstm_cell_compute_gradient_wy(timestamp, expected_output);
    matrix_add_dest(gradients->w_y, wy, gradients->w_y);
    // Calculate gradient for the cell output bias.
    struct vector *by = lstm_cell_compute_gradient_by(timestamp, expected_output);
    vector_add_dest(gradients->b_y, by, gradients->b_y);
    // Calculate gradient for the output gate weights.
    struct matrix *wo = lstm_cell_compute_gradient_wo(timestamp, params, expected_output);
    matrix_add_dest(gradients->w_o, wo, gradients->w_o);
    // Calculate gradient for the output gate bias.
    struct vector *bo = lstm_cell_compute_gradient_bo(timestamp, params, expected_output);
    vector_add_dest(gradients->b_o, bo, gradients->b_o);
    // Calculate gradient for the forget gate weights.
    struct matrix *wf = lstm_cell_compute_gradient_wf(timestamp, params, expected_output);
    matrix_add_dest(gradients->w_f, wf, gradients->w_f);
    // Calculate gradient for the forget gate bias.
    struct vector *bf = lstm_cell_compute_gradient_bf(timestamp, params, expected_output);
    vector_add_dest(gradients->b_f, bf, gradients->b_f);
    // Calculate gradient for the input gate weights.
    struct matrix *wi = lstm_cell_compute_gradient_wi(timestamp, params, expected_output);
    matrix_add_dest(gradients->w_i, wi, gradients->w_i);
    // Calculate gradient for the input gate bias.
    struct vector *bi = lstm_cell_compute_gradient_bi(timestamp, params, expected_output);
    vector_add_dest(gradients->b_i, bi, gradients->b_i);
    // Calculate gradient for the candidate gate weights.
    struct matrix *wc = lstm_cell_compute_gradient_wc(timestamp, params, expected_output);
    matrix_add_dest(gradients->w_c, wc, gradients->w_c);
    // Calculate gradient for the candidate gate bcas.
    struct vector *bc = lstm_cell_compute_gradient_bc(timestamp, params, expected_output);
    vector_add_dest(gradients->b_c, bc, gradients->b_c);
    // Move the cursor backward to the previous timestamp.
    lstm_cell_timestamps_prev(cell);
    timestamp = lstm_cell_timestamps_current(cell);
    // Release Memory.
    matrix_destroy(wy);
    vector_destroy(by);
    matrix_destroy(wo);
    vector_destroy(bo);
    matrix_destroy(wf);
    vector_destroy(bf);
    matrix_destroy(wi);
    vector_destroy(bi);
    matrix_destroy(wc);
    vector_destroy(bc);
  }
  // Returns the gradients of the cell.
  return gradients;
}

/**
 * {@inheritdoc}
 */
void lstm_cell_update_trainable_params(struct LSTMCell *cell, struct LSTMCellTrainableParams *gradients) {
  // The Cell learning rate.
  long double learning_rate = cell->learning_rate;
  // The Cell trainable parameters.
  struct LSTMCellTrainableParams *params = cell->params;
  // Applies the computed gradients to update the cell output weights.
  matrix_scalar_mul_dest(learning_rate, gradients->w_y, gradients->w_y);
  matrix_sub_dest(params->w_y, gradients->w_y, params->w_y);
  // Applies the computed gradients to update the cell output bias.
  vector_scalar_mul_dest(learning_rate, gradients->b_y, gradients->b_y);
  vector_sub_dest(params->b_y, gradients->b_y, params->b_y);
  // Applies the computed gradients to update the output gate weights.
  matrix_scalar_mul_dest(learning_rate, gradients->w_o, gradients->w_o);
  matrix_sub_dest(params->w_o, gradients->w_o, params->w_o);
  // Applies the computed gradients to update the output gate bias.
  vector_scalar_mul_dest(learning_rate, gradients->b_o, gradients->b_o);
  vector_sub_dest(params->b_o, gradients->b_o, params->b_o);
  // Applies the computed gradients to update the forget gate weights.
  matrix_scalar_mul_dest(learning_rate, gradients->w_f, gradients->w_f);
  matrix_sub_dest(params->w_f, gradients->w_f, params->w_f);
  // Applies the computed gradients to update the forget gate bias.
  vector_scalar_mul_dest(learning_rate, gradients->b_f, gradients->b_f);
  vector_sub_dest(params->b_f, gradients->b_f, params->b_f);
  // Applies the computed gradients to update the input gate weights.
  matrix_scalar_mul_dest(learning_rate, gradients->w_i, gradients->w_i);
  matrix_sub_dest(params->w_i, gradients->w_i, params->w_i);
  // Applies the computed gradients to update the input gate bias.
  vector_scalar_mul_dest(learning_rate, gradients->b_i, gradients->b_i);
  vector_sub_dest(params->b_i, gradients->b_i, params->b_i);
  // Applies the computed gradients to update the candidate gate weights.
  matrix_scalar_mul_dest(learning_rate, gradients->w_c, gradients->w_c);
  matrix_sub_dest(params->w_c, gradients->w_c, params->w_c);
  // Applies the computed gradients to update the candidate gate bias.
  vector_scalar_mul_dest(learning_rate, gradients->b_c, gradients->b_c);
  vector_sub_dest(params->b_c, gradients->b_c, params->b_c);
}

/**
 * {@inheritdoc}
 */
struct LSTMCellTrainingResult *lstm_cell_train(struct LSTMCell *cell, struct vector **inputs, struct vector **outputs) {
  // 1. Forward Propagation: The input data is passed through the network,
  // layer by layer, to produce an output.
  for (size_t i = 0; i < cell->units; i++) {
    if (lstm_cell_forward(cell, inputs[i]) == 1) {
      return NULL;
    }
  }
  // 2. Loss Calculation: The output is compared to the target output using a
  // loss function, which quantifies the difference between the predicted and
  // actual values.
  struct LSTMCellTrainingResult *training_result = lstm_cell_training_result_compute(cell, outputs);
  if (training_result == NULL) {
    return NULL;
  }
  // 3. Backward Propagation: The network computes the gradient of the loss
  // function with respect to each weight and bias. This step uses algorithms
  // like backpropagation.
  struct LSTMCellTrainableParams *gradients = lstm_cell_backward(cell, inputs, outputs);
  if (gradients == NULL) {
    return NULL;
  }
  // 4. Parameter Update: The weights and biases are updated using an
  // optimization algorithm (e.g., stochastic gradient descent, Adam)
  // to minimize the loss function.
  lstm_cell_update_trainable_params(cell, gradients);
  // 5. Release Memory.
  lstm_cell_trainable_params_destroy(gradients);
  // Return the training result.
  return training_result;
}
