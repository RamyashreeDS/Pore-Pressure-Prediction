#!/bin/zsh
# Convert a .docx to PDF with Microsoft Word (used only to check the layout).
# Word reuses an already-open document with the same name, and its AppleScript
# "close" does not work here, so each check converts a uniquely named copy.
in="$1"; out="${in%.docx}.pdf"
chk="${in:h:h:h}/word_build/check_$(date +%H%M%S).docx"; cp "$in" "$chk"
osascript <<OSA
set inPath to POSIX file "$chk"
set outPath to "${chk%.docx}.pdf"
with timeout of 600 seconds
tell application "Microsoft Word"
    open inPath
    set d to active document
    save as d file name outPath file format format PDF
end tell
end timeout
OSA
mv "${chk%.docx}.pdf" "$out" && rm -f "$chk"
echo "$out"
