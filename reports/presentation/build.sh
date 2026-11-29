#!/bin/sh
# Run from anywhere: sh reports/presentation/build.sh 7
# Replace 7 with the team number verified on Canvas. With no argument, uses N.
set -eu
cd "$(dirname "$0")"
team_number=${1:-N}
case "$team_number" in
  N) ;;
  ''|*[!0-9]*) echo 'Usage: sh build.sh [team-number]' >&2; exit 2 ;;
esac
mkdir -p build
job="Team${team_number}_Slides"
pdflatex -halt-on-error -interaction=batchmode -output-directory=build -jobname="$job" slides.tex
pdflatex -halt-on-error -interaction=batchmode -output-directory=build -jobname="$job" slides.tex
cp "build/$job.pdf" "$job.pdf"
pdflatex -halt-on-error -interaction=batchmode -output-directory=build -jobname=Speaker_Notes '\def\Speakernotes{1}\input{slides.tex}'
pdflatex -halt-on-error -interaction=batchmode -output-directory=build -jobname=Speaker_Notes '\def\Speakernotes{1}\input{slides.tex}'
cp build/Speaker_Notes.pdf Speaker_Notes.pdf
echo "Created $job.pdf (slides) and Speaker_Notes.pdf (rehearsal only)."
