#include <stdio.h>
#include "../include/lstm.h"

/**
 * Main controller function.
 *
 * @param int argc
 *   The number of arguments passed by the user in the command line.
 * @param array argv
 *   Array of char, the arguments names.
 *
 * @return int
 *   The constant that represent the exit status.
 */
int main(int argc, char const *argv[]) {
  // Create a single LSTM cell object.
  int units = 10;
  int input_size = 3;
  int hidden_size = 3;
  struct LSTMCell *cell = lstm_cell_create(units, input_size, hidden_size);
  if (cell == NULL) {
    printf("cell is null\n");
  }
  // Print the LSTM cell object.
  lstm_cell_print(cell);
  // Set the Inital Cell State, Hidden State and Input values.
  long double c[3] = {7, 8, 9};
  long double h[3] = {4, 5, 6};
  long double i[3] = {1, 2, 3};

  struct vector *input = vector_create(input_size);
  struct vector *h_prev = vector_create(hidden_size);
  struct vector *c_prev = vector_create(hidden_size);
  for (size_t j = 0; j < input_size; j++) {
    vector_setl(c_prev, j, c[j]);
    vector_setl(h_prev, j, h[j]);
    vector_setl(input, j, i[j]);
  }
  vector_print(c_prev);
  vector_print(h_prev);
  vector_print(input);
  // Set initial state values.
  lstm_cell_init(cell, h_prev, c_prev);
  // Do the first forward pass.
  lstm_cell_forward(cell, input);
  // Clean up the LSTM cell object.
  lstm_cell_destroy(cell);
  vector_destroy(input);
  vector_destroy(h_prev);
  vector_destroy(c_prev);
  // Return success response.
  return 0;
}
