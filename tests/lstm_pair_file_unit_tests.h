/**
 * @file lstm_pair_file_unit_tests.h
 * @brief The tests of the file of an encoder-decoder: what comes back, and which files are refused.
 */

#ifndef LSTM_PAIR_FILE_UNIT_TESTS_H
#define LSTM_PAIR_FILE_UNIT_TESTS_H

/**
 * Check that a saved pair comes back bit for bit, and what is refused as a pair's file.
 *
 * @return int
 *   EXIT_SUCCESS when all checks passed; otherwise EXIT_FAILURE.
 */
int run_lstm_pair_file_unit_tests(void);

#endif // LSTM_PAIR_FILE_UNIT_TESTS_H
