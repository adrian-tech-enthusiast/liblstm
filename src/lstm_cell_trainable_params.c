#include <stdio.h>
#include <allocator.h>
#include "lstm_cell_trainable_params.h"

/**
 * Tell whether one of the weights or biases is missing.
 *
 * @param const struct lstm_cell_trainable_params *params
 *   The parameters.
 *
 * @return int
 *   1 when one of them is NULL; otherwise 0.
 */
static int lstm_cell_trainable_params_has_null(const struct lstm_cell_trainable_params *params) {
  if (params->w_f == NULL || params->b_f == NULL || params->w_i == NULL || params->b_i == NULL || params->w_c == NULL || params->b_c == NULL || params->w_o == NULL || params->b_o == NULL || params->w_y == NULL || params->b_y == NULL) {
    return 1;
  }
  return 0;
}

/**
 * Allocate the trainable parameters with zero weights and biases.
 *
 * @param struct lstm_cell *cell
 *   The LSTM cell object to set weight and bias values.
 *
 * @return struct lstm_cell_trainable_params*
 *   The pointer to the lstm_cell_trainable_params object, otherwise NULL.
 */
static struct lstm_cell_trainable_params *lstm_cell_trainable_params_allocate(struct lstm_cell *cell) {
  // Allocate memory for the parameters.
  struct lstm_cell_trainable_params *params = allocator_allocate(1, sizeof *params);
  if (params == NULL) {
    return NULL;
  }
  // Calculate the memory size for the weight matrix and bias vector.
  int matrix_rows = cell->states_size;
  int matrix_columns = cell->input_size + cell->states_size;
  int vector_capacity = matrix_rows;
  // Initialize weights and biases at zero.
  // 1. Forget Gate.
  params->w_f = matrix_create(matrix_rows, matrix_columns);
  params->b_f = vector_create_zeros(vector_capacity);
  // 2. Input Gate.
  params->w_i = matrix_create(matrix_rows, matrix_columns);
  params->b_i = vector_create_zeros(vector_capacity);
  // 3. Candidate Gate.
  params->w_c = matrix_create(matrix_rows, matrix_columns);
  params->b_c = vector_create_zeros(vector_capacity);
  // 4. Output Gate.
  params->w_o = matrix_create(matrix_rows, matrix_columns);
  params->b_o = vector_create_zeros(vector_capacity);
  // 5. Cell Output.
  params->w_y = matrix_create(cell->output_size, cell->states_size);
  params->b_y = vector_create_zeros(cell->output_size);
  // Check for allocation failures across all gates and cell output.
  if (lstm_cell_trainable_params_has_null(params) != 0) {
    // Clean up on failure.
    lstm_cell_trainable_params_destroy(params);
    return NULL;
  }
  // Return the initialized LSTM cell parameters.
  return params;
}

/**
 * Fill the weights of allocated parameters from the caller's generator.
 *
 * @param struct lstm_cell_trainable_params *params
 *   The parameters, allocated with zero weights.
 * @param struct lstm_cell *cell
 *   The LSTM cell object that gives the weight range.
 * @param vector_uniform_function uniform
 *   The caller's generator for the initial weights.
 * @param void *state
 *   The caller's state for the generator.
 *
 * @return int
 *   1 when a fill failed; otherwise 0.
 */
static int lstm_cell_trainable_params_fill_random(struct lstm_cell_trainable_params *params, struct lstm_cell *cell, vector_uniform_function uniform, void *state) {
  // Fill each weight matrix from the generator into the range the cell gives.
  int status = matrix_fill_random(params->w_f, cell->min, cell->max, uniform, state);
  status += matrix_fill_random(params->w_i, cell->min, cell->max, uniform, state);
  status += matrix_fill_random(params->w_c, cell->min, cell->max, uniform, state);
  status += matrix_fill_random(params->w_o, cell->min, cell->max, uniform, state);
  status += matrix_fill_random(params->w_y, cell->min, cell->max, uniform, state);
  return status;
}

/** {@inheritdoc} */
struct lstm_cell_trainable_params *lstm_cell_trainable_params_create(struct lstm_cell *cell, vector_uniform_function uniform, void *state) {
  // A missing generator gives no initial weights.
  if (uniform == NULL) {
    return NULL;
  }
  // Allocate the parameters with zero weights and biases.
  struct lstm_cell_trainable_params *params = lstm_cell_trainable_params_allocate(cell);
  if (params == NULL) {
    return NULL;
  }
  // Fill the weights from the caller's generator.
  if (lstm_cell_trainable_params_fill_random(params, cell, uniform, state) != 0) {
    lstm_cell_trainable_params_destroy(params);
    return NULL;
  }
  // Return the initialized LSTM cell parameters.
  return params;
}

/** {@inheritdoc} */
struct lstm_cell_trainable_params *lstm_cell_trainable_params_create_zeros(struct lstm_cell *cell) {
  // The allocated parameters already hold zero weights and biases.
  return lstm_cell_trainable_params_allocate(cell);
}

/** {@inheritdoc} */
void lstm_cell_trainable_params_destroy(struct lstm_cell_trainable_params *params) {
  if (params == NULL) {
    return;
  }
  // Releases memory for weights and biases.
  // 1. Forget Gate.
  matrix_destroy(params->w_f);
  vector_destroy(params->b_f);
  params->w_f = NULL;
  params->b_f = NULL;
  // 2. Input Gate.
  matrix_destroy(params->w_i);
  vector_destroy(params->b_i);
  params->w_i = NULL;
  params->b_i = NULL;
  // 3. Candidate Gate.
  matrix_destroy(params->w_c);
  vector_destroy(params->b_c);
  params->w_c = NULL;
  params->b_c = NULL;
  // 4. Output Gate.
  matrix_destroy(params->w_o);
  vector_destroy(params->b_o);
  params->w_o = NULL;
  params->b_o = NULL;
  // 5. Cell Output.
  matrix_destroy(params->w_y);
  vector_destroy(params->b_y);
  params->w_y = NULL;
  params->b_y = NULL;
  // Release the base params memory.
  allocator_free(params);
}

/** {@inheritdoc} */
void lstm_cell_trainable_params_print(const struct lstm_cell_trainable_params *params) {
  if (params == NULL) {
    return;
  }
  printf("------------- Forget Gate ------------- \n");
  printf("- Weights: \n");
  matrix_print(params->w_f);
  printf("- Bias: \n");
  vector_print(params->b_f);

  printf("------------- Input Gate ------------- \n");
  printf("- Weights: \n");
  matrix_print(params->w_i);
  printf("- Bias: \n");
  vector_print(params->b_i);

  printf("------------- Candidate Gate ------------- \n");
  printf("- Weights: \n");
  matrix_print(params->w_c);
  printf("- Bias: \n");
  vector_print(params->b_c);

  printf("------------- Output Gate ------------- \n");
  printf("- Weights: \n");
  matrix_print(params->w_o);
  printf("- Bias: \n");
  vector_print(params->b_o);

  printf("------------- Cell Output ------------- \n");
  printf("- Weights: \n");
  matrix_print(params->w_y);
  printf("- Bias: \n");
  vector_print(params->b_y);
}
