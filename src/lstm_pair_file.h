/**
 * @file lstm_pair_file.h
 * @brief How to tell the two kinds of file apart.
 */
#ifndef LSTM_PAIR_FILE_H
#define LSTM_PAIR_FILE_H

#include <json.h>

/**
 * Tell whether a file holds an encoder-decoder.
 *
 * @param struct json *file
 *   What is in the file.
 *
 * @return int
 *   1 when it says so; otherwise 0.
 */
int lstm_internal_file_is_pair(struct json *file);

#endif // LSTM_PAIR_FILE_H
