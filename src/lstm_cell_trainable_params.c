#include <stdlib.h>
#include <stdio.h>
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

/** {@inheritdoc} */
struct lstm_cell_trainable_params *lstm_cell_trainable_params_create(struct lstm_cell *cell) {
  // Allocate memory.
  size_t params_size = sizeof(struct lstm_cell_trainable_params);
  struct lstm_cell_trainable_params *params = malloc(params_size);
  if (params == NULL) {
    return NULL;
  }
  // Calculate the memory size for the weight matrix and bias vector.
  int matrix_rows = cell->states_size;
  int matrix_columns = cell->input_size + cell->states_size;
  int vector_capacity = matrix_rows;
  // Initialize weights and biases.
  // 1. Forget Gate.
  params->w_f = matrix_create_random(matrix_rows, matrix_columns, cell->min, cell->max);
  params->b_f = vector_create_zeros(vector_capacity);
  // 2. Input Gate.
  params->w_i = matrix_create_random(matrix_rows, matrix_columns, cell->min, cell->max);
  params->b_i = vector_create_zeros(vector_capacity);
  // 3. Candidate Gate.
  params->w_c = matrix_create_random(matrix_rows, matrix_columns, cell->min, cell->max);
  params->b_c = vector_create_zeros(vector_capacity);
  // 4. Output Gate.
  params->w_o = matrix_create_random(matrix_rows, matrix_columns, cell->min, cell->max);
  params->b_o = vector_create_zeros(vector_capacity);
  // 5. Cell Output.
  params->w_y = matrix_create_random(cell->output_size, cell->states_size, cell->min, cell->max);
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
  free(params);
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
