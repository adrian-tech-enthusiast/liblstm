#include <stdio.h>
#include <stdlib.h>
#include "../include/lstm.h"

/**
 * {@inheritdoc}
 */
struct LSTMCell *lstm_cell_create(int input_size, int hidden_size) {
   size_t cell_size = sizeof(struct LSTMCell);
   struct LSTMCell *cell = (struct LSTMCell *)malloc(cell_size);
   if (cell == NULL) {
      return NULL;
   }
   // Init LSTM cell properties.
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
   if (cell->w_f == NULL || cell->b_f) {
      lstm_cell_destroy(cell);
      return NULL;
   }
   // 2. Input Gate.
   cell->w_i = matrix_create(matrix_rows, matrix_columns);
   cell->b_i = vector_create(vector_capacity);
   if (cell->w_i == NULL || cell->b_i) {
      lstm_cell_destroy(cell);
      return NULL;
   }
   // 3. Candidate Gate.
   cell->w_c = matrix_create(matrix_rows, matrix_columns);
   cell->b_c = vector_create(vector_capacity);
   if (cell->w_c == NULL || cell->b_c) {
      lstm_cell_destroy(cell);
      return NULL;
   }
   // 4. Output Gate.
   cell->w_o = matrix_create(matrix_rows, matrix_columns);
   cell->b_o = vector_create(vector_capacity);
   if (cell->w_o == NULL || cell->b_o) {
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
   // Releases the specified block of memory booked for the base cell.
   free(cell);
   cell = NULL;
}

/**
 * {@inheritdoc}
 */
void lstm_cell_forward(struct LSTMCell *cell, const long double *input) {
   // @todo: Complete this implementation.
}

/**
 * {@inheritdoc}
 */
void lstm_cell_backward(struct LSTMCell *cell, const long double *input, const long double learning_rate) {
   // @todo: Complete this implementation.
}
