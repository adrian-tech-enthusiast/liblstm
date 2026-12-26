#include <stdio.h>
#include <allocator.h>
#include <activation.h>
#include "../include/lstm.h"
#include "lstm_cell_internal.h"
#include "lstm_cell_timestamp.h"
#include "lstm_cell_trainable_params.h"
#include "lstm_cell_compute.h"
#include "lstm_cell_training_result.h"

/**
 * Tell whether the measures of a new cell can't be used.
 *
 * @param int units
 *   The number of units.
 * @param int input_size
 *   The number of inputs.
 * @param int output_size
 *   The number of outputs.
 * @param int states_size
 *   The number of values in the hidden state and in the cell state.
 * @param double learning_rate
 *   The learning rate.
 *
 * @return int
 *   1 when a size is not positive or the learning rate is negative; otherwise 0.
 */
static int lstm_cell_has_wrong_measures(int units, int input_size, int output_size, int states_size, double learning_rate) {
  if (units <= 0 || input_size <= 0 || output_size <= 0 || states_size <= 0 || learning_rate < 0) {
    return 1;
  }
  return 0;
}

/**
 * Allocate an LSTM cell and set its measures, leaving its params for the caller.
 *
 * @param int units
 *   The number of units.
 * @param int input_size
 *   The number of inputs.
 * @param int output_size
 *   The number of outputs.
 * @param int states_size
 *   The number of values in the hidden state and in the cell state.
 * @param double learning_rate
 *   The learning rate.
 *
 * @return struct lstm_cell*
 *   The pointer to the lstm_cell object, otherwise NULL.
 */
static struct lstm_cell *lstm_cell_allocate(int units, int input_size, int output_size, int states_size, double learning_rate) {
  // Validate parameters to ensure they are positive.
  if (lstm_cell_has_wrong_measures(units, input_size, output_size, states_size, learning_rate) != 0) {
    return NULL;
  }
  // Allocate memory for the LSTM cell structure.
  struct lstm_cell *cell = allocator_allocate(1, sizeof *cell);
  if (cell == NULL) {
    return NULL;
  }
  // Initialize LSTM cell properties with provided values.
  cell->units = units;
  cell->input_size = input_size;
  cell->output_size = output_size;
  cell->states_size = states_size;
  cell->learning_rate = learning_rate;
  cell->offset = 0;
  cell->timestamps = NULL;
  cell->params = NULL;
  cell->min = 0.0;
  cell->max = 1.0;
  // Return the allocated LSTM cell object.
  return cell;
}

/** {@inheritdoc} */
struct lstm_cell *lstm_cell_create(int units, int input_size, int output_size, int states_size, double learning_rate, vector_uniform_function uniform, void *state) {
  // Allocate the cell without its trainable parameters.
  struct lstm_cell *cell = lstm_cell_allocate(units, input_size, output_size, states_size, learning_rate);
  if (cell == NULL) {
    return NULL;
  }
  // Initialize trainable params(weights and biases) from the caller's generator.
  cell->params = lstm_cell_trainable_params_create(cell, uniform, state);
  // Checks for failures.
  if (cell->params == NULL) {
    // If initialization of trainable parameters fails, destroy the cell and return NULL.
    lstm_cell_destroy(cell);
    return NULL;
  }
  // Return the created LSTM cell object.
  return cell;
}

/** {@inheritdoc} */
struct lstm_cell *lstm_cell_create_zeros(int units, int input_size, int output_size, int states_size, double learning_rate) {
  // Allocate the cell without its trainable parameters.
  struct lstm_cell *cell = lstm_cell_allocate(units, input_size, output_size, states_size, learning_rate);
  if (cell == NULL) {
    return NULL;
  }
  // Initialize trainable params with zero weights and biases.
  cell->params = lstm_cell_trainable_params_create_zeros(cell);
  if (cell->params == NULL) {
    // If initialization of trainable parameters fails, destroy the cell and return NULL.
    lstm_cell_destroy(cell);
    return NULL;
  }
  // Return the created LSTM cell object.
  return cell;
}

/** {@inheritdoc} */
void lstm_cell_destroy(struct lstm_cell *cell) {
  if (cell == NULL) {
    // No action required for a NULL pointer.
    return;
  }
  // Free memory allocated for trainable parameters.
  lstm_cell_trainable_params_destroy(cell->params);
  // Free memory allocated for timestamps.
  lstm_cell_timestamps_destroy(cell);
  // Free the memory for the LSTM cell structure itself.
  allocator_free(cell);
}

/** {@inheritdoc} */
int lstm_cell_init(struct lstm_cell *cell) {
  // Initialize the timestamps for the LSTM cell.
  struct lstm_cell_timestamp *first_timestamp = lstm_cell_timestamps_init(cell);
  if (first_timestamp == NULL) {
    // Failure in timestamp initialization.
    return 1;
  }
  // Create and initialize hidden and cell state vectors with zeros.
  return lstm_cell_reset(cell);
}

/** {@inheritdoc} */
int lstm_cell_reset(struct lstm_cell *cell) {
  if (cell == NULL) {
    // Return error if the cell is NULL.
    fprintf(stderr, "Error: LSTM cell pointer is NULL.\n");
    return 1;
  }
  // Reset timestamps and get the first timestamp.
  struct lstm_cell_timestamp *first_timestamp = lstm_cell_timestamps_reset(cell);
  if (first_timestamp == NULL) {
    // Failure in resetting timestamps.
    fprintf(stderr, "Error: Failed to reset timestamps in lstm_cell_timestamps_reset().\n");
    return 1;
  }
  // Clean any previous memory state values
  if (first_timestamp->in_h != NULL) {
    vector_destroy(first_timestamp->in_h);
    first_timestamp->in_h = NULL;
  }
  if (first_timestamp->in_c != NULL) {
    vector_destroy(first_timestamp->in_c);
    first_timestamp->in_c = NULL;
  }
  // Create and initialize hidden and cell state vectors with zeros
  first_timestamp->in_h = vector_create_zeros(cell->states_size);
  first_timestamp->in_c = vector_create_zeros(cell->states_size);
  // Check if vector allocation was successful
  if (first_timestamp->in_h == NULL || first_timestamp->in_c == NULL) {
    vector_destroy(first_timestamp->in_h);
    vector_destroy(first_timestamp->in_c);
    fprintf(stderr, "Error: Failed to create zero-initialized vectors for hidden and cell states.\n");
    return 1;
  }
  // Return a success exit code.
  return 0;
}

/**
 * Tell whether one of the vectors is missing.
 *
 * @param const struct vector *const *vectors
 *   The vectors.
 * @param size_t vector_count
 *   How many there are.
 *
 * @return int
 *   1 when one of them is NULL; otherwise 0.
 */
static int lstm_cell_has_null_vector(const struct vector *const *vectors, size_t vector_count) {
  for (size_t i = 0; i < vector_count; i++) {
    if (vectors[i] == NULL) {
      return 1;
    }
  }
  return 0;
}

/**
 * Performs a single forward pass step for an LSTM cell at a given timestamp.
 *
 * @param struct lstm_cell *cell
 *   Pointer to the LSTM cell.
 * @param struct lstm_cell_timestamp *timestamp
 *   Current timestamp in the forward pass.
 * @param struct vector *input
 *   Input vector for the current timestep.
 *
 * @return struct lstm_cell_timestamp*
 *   Pointer to the updated timestamp with computed states, or NULL on failure.
 */
static struct lstm_cell_timestamp *lstm_cell_forward_step(struct lstm_cell *cell, struct lstm_cell_timestamp *timestamp, struct vector *input) {
  // Retrieve previous hidden and cell states.
  struct vector *h_prev = timestamp->in_h;
  struct vector *c_prev = timestamp->in_c;
  // Get the cell trainable parameters.
  struct lstm_cell_trainable_params *params = cell->params;
  // Concatenate input and previous hidden state.
  struct vector *concat = vector_concatenate(input, h_prev);
  if (concat == NULL) {
    return NULL;
  }
  // Compute Forget Gate: f = sigmoid(Wf * [xt, at-1] + bf). Wᵥ
  struct vector *f = lstm_cell_compute_gate(params->w_f, concat, params->b_f, &isigmoid);
  // Compute Input Gate:  i = sigmoid(Wi * [xt, at-1] + bi).
  struct vector *i = lstm_cell_compute_gate(params->w_i, concat, params->b_i, &isigmoid);
  // Compute Candidate Gate: c = tanh(Wc * [xt, at-1] + bc).
  struct vector *c = lstm_cell_compute_gate(params->w_c, concat, params->b_c, &itanh);
  // Compute Output Gate: o = sigmoid(Wo x [xt, at-1] + bo).
  struct vector *o = lstm_cell_compute_gate(params->w_o, concat, params->b_o, &isigmoid);
  // Cell State Update Mechanism: c_next = (f x c_prev) + (i x c).
  struct vector *c_next = lstm_cell_compute_cell_state(f, c_prev, i, c);
  // Hidden State Update Mechanism: h_next = o x tanh(c_next).
  struct vector *h_next = lstm_cell_compute_hidden_state(o, c_next, &itanh);
  // Cell Output: y = Wy x h_next + by.
  struct vector *output = lstm_cell_compute_gate(params->w_y, h_next, params->b_y, NULL);
  // @todo: complete this.
  // Check for any failures in vector operations.
  const struct vector *results[] = {f, i, c, o, c_next, h_next, output};
  size_t result_count = sizeof(results) / sizeof(results[0]);
  if (lstm_cell_has_null_vector(results, result_count) != 0) {
    // Clean up allocated vectors before returning NULL.
    vector_destroy(f);
    vector_destroy(i);
    vector_destroy(c);
    vector_destroy(o);
    vector_destroy(c_next);
    vector_destroy(h_next);
    vector_destroy(output);
    vector_destroy(concat);
    return NULL;
  }
  // Update timestamp with computed states and cache values.
  timestamp->out_h = h_next;
  timestamp->out_c = c_next;
  timestamp->output = output;
  timestamp->cache_f = f;
  timestamp->cache_i = i;
  timestamp->cache_c = c;
  timestamp->cache_o = o;
  timestamp->cache_x = concat;
  // Return the updated timestamp.
  return timestamp;
}

/** {@inheritdoc} */
int lstm_cell_forward(struct lstm_cell *cell, struct vector **inputs) {
  // Reset timestamps and get the first timestamp.
  struct lstm_cell_timestamp *timestamp = lstm_cell_timestamps_reset(cell);
  if (timestamp == NULL) {
    // Failure in resetting timestamps.
    fprintf(stderr, "Error: Failed to reset timestamps in lstm_cell_timestamps_reset().\n");
    return 1;
  }
  // Process each timestamp in the forward pass.
  while (timestamp != NULL) {
    // Perform forward pass for the current timestamp and update the timestamp with computed states.
    struct lstm_cell_timestamp *result = lstm_cell_forward_step(cell, timestamp, inputs[timestamp->id]);
    if (result == NULL) {
      // Forward pass failed.
      fprintf(stderr, "Error: Forward pass failed at timestamp %d in lstm_cell_forward_step().\n", timestamp->id);
      return 1;
    }
    // Move to the next timestamp in the sequence.
    timestamp = lstm_cell_timestamps_next(cell);
    // Update the input states for the next timestamp.
    if (timestamp != NULL) {
      timestamp->in_h = vector_clone(result->out_h);
      timestamp->in_c = vector_clone(result->out_c);
      // Check for valid values.
      if (timestamp->in_h == NULL || timestamp->in_c == NULL) {
        // Forward pass failed.
        fprintf(stderr, "Error: Failed to clone input states at timestamp %d in lstm_cell_forward_step().\n", timestamp->id);
        return 1;
      }
    }
  }
  // Return a success exit code.
  return 0;
}

/**
 * Performs a single backward pass step for the LSTM cell at a given timestamp.
 *
 * @param struct lstm_cell *cell
 *   Pointer to the LSTM cell.
 * @param struct lstm_cell_trainable_params *gradients
 *   Struct containing the accumulated gradients to be updated.
 * @param struct lstm_cell_timestamp *timestamp
 *   Current timestep in the backward pass.
 * @param struct vector *expected_output
 *   Expected output vector for the current timestep.
 */
static void lstm_cell_backward_step(struct lstm_cell *cell, struct lstm_cell_trainable_params *gradients, struct lstm_cell_timestamp *timestamp, struct vector *expected_output) {
  // Retrieve the trainable parameters.
  struct lstm_cell_trainable_params *params = cell->params;
  // Compute and accumulate gradient for the cell output weights.
  struct matrix *wy = lstm_cell_compute_gradient_wy(timestamp, expected_output);
  matrix_add_dest(gradients->w_y, wy, gradients->w_y);
  matrix_destroy(wy);
  // Compute and accumulate gradient for the cell output bias.
  struct vector *by = lstm_cell_compute_gradient_by(timestamp, expected_output);
  vector_add_dest(gradients->b_y, by, gradients->b_y);
  vector_destroy(by);
  // Compute and accumulate gradient for the output gate weights.
  struct matrix *wo = lstm_cell_compute_gradient_wo(timestamp, params, expected_output);
  matrix_add_dest(gradients->w_o, wo, gradients->w_o);
  matrix_destroy(wo);
  // Compute and accumulate gr7adient for the output gate bias.
  struct vector *bo = lstm_cell_compute_gradient_bo(timestamp, params, expected_output);
  vector_add_dest(gradients->b_o, bo, gradients->b_o);
  vector_destroy(bo);
  // Compute and accumulate gradient for the forget gate weights.
  struct matrix *wf = lstm_cell_compute_gradient_wf(timestamp, params, expected_output);
  matrix_add_dest(gradients->w_f, wf, gradients->w_f);
  matrix_destroy(wf);
  // Compute and accumulate gradient for the forget gate bias.
  struct vector *bf = lstm_cell_compute_gradient_bf(timestamp, params, expected_output);
  vector_add_dest(gradients->b_f, bf, gradients->b_f);
  vector_destroy(bf);
  // Compute and accumulate gradient for the input gate weights.
  struct matrix *wi = lstm_cell_compute_gradient_wi(timestamp, params, expected_output);
  matrix_add_dest(gradients->w_i, wi, gradients->w_i);
  matrix_destroy(wi);
  // Compute and accumulate gradient for the input gate bias.
  struct vector *bi = lstm_cell_compute_gradient_bi(timestamp, params, expected_output);
  vector_add_dest(gradients->b_i, bi, gradients->b_i);
  vector_destroy(bi);
  // Compute and accumulate gradient for the candidate gate weights.
  struct matrix *wc = lstm_cell_compute_gradient_wc(timestamp, params, expected_output);
  matrix_add_dest(gradients->w_c, wc, gradients->w_c);
  matrix_destroy(wc);
  // Compute and accumulate gradient for the candidate gate bias.
  struct vector *bc = lstm_cell_compute_gradient_bc(timestamp, params, expected_output);
  vector_add_dest(gradients->b_c, bc, gradients->b_c);
  vector_destroy(bc);
}

/** {@inheritdoc} */
struct lstm_cell_trainable_params *lstm_cell_backward(struct lstm_cell *cell, struct vector **inputs, struct vector **outputs) {
  // Initialize gradients for trainable parameters, starting at zero.
  struct lstm_cell_trainable_params *gradients = lstm_cell_trainable_params_create_zeros(cell);
  if (gradients == NULL) {
    // Failed to create gradients.
    return NULL;
  }
  // Get the last timestamp to start the backward iteration.
  struct lstm_cell_timestamp *timestamp = lstm_cell_timestamps_end(cell);
  if (timestamp == NULL) {
    // No timestamps available; cleanup and return NULL.
    lstm_cell_trainable_params_destroy(gradients);
    return NULL;
  }
  // Iterate through the cell timestamps in reverse order, calculate and accumulate gradients at each timestamp.
  while (timestamp != NULL) {
    // Get the expected output for this timestamp.
    struct vector *expected_output = outputs[timestamp->id];
    // Compute gradients fro this timestamp.
    lstm_cell_backward_step(cell, gradients, timestamp, expected_output);
    // Move the cursor backward to the previous timestamp.
    timestamp = lstm_cell_timestamps_prev(cell);
  }
  // Return the accumulated gradients.
  return gradients;
}

/** {@inheritdoc} */
void lstm_cell_update_trainable_params(struct lstm_cell *cell, struct lstm_cell_trainable_params *gradients) {
  // Retrieve the Cell learning rate.
  double learning_rate = cell->learning_rate;
  // The Cell trainable parameters.
  struct lstm_cell_trainable_params *params = cell->params;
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

/** {@inheritdoc} */
struct lstm_cell_training_result *lstm_cell_train(struct lstm_cell *cell, struct vector **inputs, struct vector **outputs) {
  // 0. Clears the hidden and cell states, initializing them to zeros. This function
  // ensures that the network does not use stale information from previous time steps,
  // allowing it to learn effectively over time.
  if (lstm_cell_reset(cell) == 1) {
    // Reset failed.
    fprintf(stderr, "Error: cell states reset failed in lstm_cell_reset().\n");
    return NULL;
  }
  // 1. Forward Propagation: The input data is passed through the network,
  // layer by layer, to produce an output.
  if (lstm_cell_forward(cell, inputs) == 1) {
    // Forward propagation failed.
    fprintf(stderr, "Error: Forward propagation failed in lstm_cell_forward().\n");
    return NULL;
  }
  // 2. Loss Calculation: The output is compared to the target output using a
  // loss function, which quantifies the difference between the predicted and
  // actual values.
  struct lstm_cell_training_result *training_result = lstm_cell_training_result_compute(cell, outputs);
  if (training_result == NULL) {
    // Training result calculation failed.
    fprintf(stderr, "Error: Loss calculation failed in lstm_cell_training_result_compute().\n");
    return NULL;
  }
  // 3. Backward Propagation: The network computes the gradient of the loss
  // function with respect to each weight and bias. This step uses algorithms
  // like backpropagation.
  struct lstm_cell_trainable_params *gradients = lstm_cell_backward(cell, inputs, outputs);
  if (gradients == NULL) {
    // Backward propagation failed.
    fprintf(stderr, "Error: Backward propagation failed in lstm_cell_backward().\n");
    return NULL;
  }
  // 4. Parameter Update: The weights and biases are updated using an
  // optimization algorithm (e.g., stochastic gradient descent, Adam)
  // to minimize the loss function.
  lstm_cell_update_trainable_params(cell, gradients);
  // 5. Free memory allocated for gradients.
  lstm_cell_trainable_params_destroy(gradients);
  // Return the result of the training.
  return training_result;
}
