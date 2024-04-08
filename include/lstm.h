#ifndef LSTM_CELL_H
#define LSTM_CELL_H

#include <matrixmath.h>

/**
 * LSTM Cell structure definition.
 */
struct LSTMCell {

   /**
    * The size for the input(vector/array).
    */
   int input_size;

   /**
    * The size for the hidden state(vector/array).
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

};

/*
 * Create a new LSTM cell object.
 *
 * @param int input_size
 *   The vector/array size for the input.
 * @param int hidden_size
 *   The vector/array size for the hidden state.
 *
 * @return struct LSTMCell*
 *   The pointer to the LSTMCell object, otherwise NULL.
 */
struct LSTMCell *lstm_cell_create(int input_size, int hidden_size);

/**
 * Free the memory associated with an LSTM cell object.
 *
 * @param struct LSTMCell* cell
 *   The cell to be clean.
 */
void lstm_cell_destroy(struct LSTMCell *cell);

/**
 * LSTM Cell forward pass.
 *
 * struct LSTMCell* cell
 *   The cell with the state values at the current timestamp.
 * @param const long double *input
 *   The cell input at the current timestamp.
 */
void lstm_cell_forward(struct LSTMCell *cell, const long double *input);

/**
 * LSTM Cell backward pass.
 *
 * struct LSTMCell* cell
 *   The cell with the state values at the current timestamp.
 * @param const long double *input
 *   The cell input at the current timestamp.
 * @param const long double learning_rate
 *   The learning rate.
 */
void lstm_cell_backward(struct LSTMCell *cell, const long double *input, const long double learning_rate);

#endif
