
#include <stdlib.h>
#include <stdio.h>
#include "lstm_cell_trainable_params.h"

/**
 * {@inheritdoc}
 */
struct LSTMCellTrainableParams *lstm_cell_trainable_params_create(struct LSTMCell *cell, const long double default_value) {
  // Allocate memory.
  size_t params_size = sizeof(struct LSTMCellTrainableParams);
  struct LSTMCellTrainableParams *params = (struct LSTMCellTrainableParams *)malloc(params_size);
  if (params == NULL) {
    return NULL;
  }
  // Calculate the memory size for the weight matrix and bias vector.
  int matrix_rows = cell->cell_state_size;
  int matrix_columns = cell->input_size + cell->hidden_size;
  int vector_capacity = matrix_rows;
  // Initialize weights and biases.
  // 1. Forget Gate.
  params->w_f = matrix_create(matrix_rows, matrix_columns);
  params->b_f = vector_create(vector_capacity);
  // 2. Input Gate.
  params->w_i = matrix_create(matrix_rows, matrix_columns);
  params->b_i = vector_create(vector_capacity);
  // 3. Candidate Gate.
  params->w_c = matrix_create(matrix_rows, matrix_columns);
  params->b_c = vector_create(vector_capacity);
  // 4. Output Gate.
  params->w_o = matrix_create(matrix_rows, matrix_columns);
  params->b_o = vector_create(vector_capacity);
  // 5. Cell Output.
  params->w_y = matrix_create(cell->output_size, cell->hidden_size);
  params->b_y = vector_create(cell->output_size);
  // Checks for failures.
  if (params->w_f == NULL || params->b_f == NULL || params->w_i == NULL || params->b_i == NULL || params->w_c == NULL || params->b_c == NULL || params->w_o == NULL || params->b_o == NULL) {
    lstm_cell_trainable_params_destroy(params);
    return NULL;
  }
  // The initial weights and bias will be zero by default.
  lstm_cell_trainable_params_set_values(params, default_value);
  // Return the LSTM cell object.
  return params;
}

/**
 * {@inheritdoc}
 */
void lstm_cell_trainable_params_destroy(struct LSTMCellTrainableParams *params) {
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
  // Releases the specified block of memory booked for the base params.
  free(params);
  params = NULL;
}

/**
 * {@inheritdoc}
 */
void lstm_cell_trainable_params_set_values(struct LSTMCellTrainableParams *params, const long double value) {
  // Set weights values.
  matrix_fill(params->w_f, value);
  matrix_fill(params->w_i, value);
  matrix_fill(params->w_c, value);
  matrix_fill(params->w_o, value);
  matrix_fill(params->w_y, value);
  // Set bias values.
  vector_fill(params->b_f, value);
  vector_fill(params->b_i, value);
  vector_fill(params->b_c, value);
  vector_fill(params->b_o, value);
  vector_fill(params->b_y, value);
}

/**
 * {@inheritdoc}
 */
void lstm_cell_trainable_params_print(const struct LSTMCellTrainableParams *params) {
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
