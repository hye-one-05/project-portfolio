# Compare review counts with per-game approval, averaging each game once.
script_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
script_dir <- dirname(normalizePath(sub("^--file=", "", script_arg[1])))
games <- read.csv(file.path(script_dir, "..", "examples", "games.csv"))
stopifnot(all(games$positive_ratings >= 0), all(games$negative_ratings >= 0))
games$total_reviews <- games$positive_ratings + games$negative_ratings
games <- subset(games, price > 0 & total_reviews > 0)
games$review_ratio <- games$positive_ratings / games$total_reviews

# Match the project convention that a game can appear in multiple genres.
genres <- strsplit(as.character(games$genres), ";", fixed = TRUE)
expanded <- games[rep(seq_len(nrow(games)), lengths(genres)), ]
expanded$genre <- unlist(genres, use.names = FALSE)
totals <- aggregate(total_reviews ~ genre, expanded, sum)
averages <- aggregate(review_ratio ~ genre, expanded, mean)
summary <- merge(totals, averages, by = "genre")
summary$review_ratio <- round(summary$review_ratio, 3)
print(summary[order(-summary$total_reviews, summary$genre), ], row.names = FALSE)
