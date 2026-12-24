# Beat the slime mould: entry

`entry.py` designs a railway from where people live. Run it as the kit does:

    python entry.py city.json network.json

It uses only the standard library, numpy and scipy, fixed step counts and no random numbers, reads nothing but
`city.json` and writes nothing but `network.json`.

How it works: it lays the shortest tree over the population peaks, grows side branches wherever a km of new track
puts the most unserved people within 1 km, and stops when the last stretch served too few people per km, a number
read from the city itself. It then closes loops with the links that remove the most single-point-of-failure track
and detour per km, and trims the weakest branch tips.

Practice score with kit 1.0: 74.1, real railway beaten in 5 of 5 cities.
