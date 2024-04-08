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
   int input_size = 3;
   int hidden_size = 3;
   struct LSTMCell *cell = lstm_cell_create(input_size, hidden_size);
   // Clean up the LSTM cell object.
   lstm_cell_destroy(cell);
   // Return success response.
   return 0;
}
