# UI review

Review of the Streamlit UI (`src/bakers/ui/app.py`, `.streamlit/config.toml`). Screens captured at
1440×900: login, demo users, failed login, empty chat (baker and co-founder). Answer rendering is
reviewed from the code only.

**Overall:** the palette and fonts are good. It reads as generic because everything else is Streamlit's
defaults with brown paint: one centred column, boxed forms, bulleted feature lists, and a big empty
page with a "Good evening, X." heading. Nothing on screen is specific to a bakery or to what this app
does differently, which is answers that cite their sources and change with your role.

## Login

1. **The form is a boxed card that fills the whole column.** The inputs are about 690px wide for a
   username. Drop the `st.form` border (`border=False`) and narrow the column to about 380px, or make
   the page two columns: brand on the left, form on the right.
2. **There's no picture and no sense of the product.** It's a big "Mise" and a small uppercase
   tagline, which is the standard AI login. Add one strong visual on cream: a texture, a line drawing
   of a bread peel, or an ingredient list in the serif. The page also needs one sentence saying what
   it does, such as "Ask your recipes, sales and policies. Every answer cites its source."
3. **The tagline style is overused.** Small, uppercase, widely spaced text is a common AI-design
   habit. Use sentence case in Fraunces italic instead.
4. **The demo users table is the most useful thing on the page, and it's hidden.** Turn it into four
   clickable role cards ("Ana · Baker", "Sam · Sales"…) that log in with one click. Reviewers will try
   every role, and having to retype `cheesecake` makes the demo slower.
5. **The failed-login error shows up inside the form**, under the button. That stretches the card and
   pushes the demo users down the page. It also showed for an empty submit; that case should be a
   field check ("Enter a username"), not a call to the API.
6. **The button stays dark brown after clicking**, so it looks stuck. That comes from Streamlit's
   focus state; restyle `:focus` and `:active`.

## Chat page, empty

7. **About 80% of the screen is empty.** The time-of-day heading and the grey line under it are the
   most generic part of the app. Replace them with 3–4 **suggested questions for the role** as
   clickable chips. `eval/questions.yaml` has good ones: "Scale the apple pie for 4 people", "Give me
   a sales report for 2024", "How many vacation days…". This also shows off the role-based access at a
   glance.
8. **The greeting is wrong some of the time.** `datetime.now()` runs on the server, in the
   container's time zone (probably UTC), not the user's. Drop it, or switch to something like "What
   are we baking today, Ana?"
9. **The chat input floats far below the content**, with a wide empty band. When there are no turns,
   put the input in the middle of the page with the suggestions under it. Move it to the bottom after
   the first message.

## Sidebar

10. **The layout is three loose items.** "Mise", the name and the role badge are each on their own
    line with uneven spacing. Combine them into one identity block: initials avatar, name, and role
    underneath, with logout as an icon button in the bottom corner.
11. **The role badge has too little contrast.** Red on dark brown for Co-founder and orange on dark
    brown for Baker are hard to read. Use the cream accent `#E0B589` as an outline or text, or give
    each role a small icon instead of a colour.
12. **"What I can help with" is a bulleted list**, a feature list that's always visible. For the
    co-founder, the first item, "Combine all of the above", comes *before* the items it refers to.
    Either sort it last, or show the capabilities as small tags or icons (search, scale, chart). Better
    still, use them as filters or example prompts.
13. **"New chat" is a disabled, outlined button that stays visible.** Hide it until there's a
    conversation, or make it the main action at the top of the sidebar, as Claude and ChatGPT do. Two
    full-width outlined buttons stacked together look like scaffolding.
14. **The sidebar has no conversation history.** Not proposing building it, but the space under the
    buttons is empty. Putting the current chat's questions there as a scrollable list of turns would
    fill it usefully.
15. **The headings have different weights**: the sidebar "Mise" is heavy and "What I can help with"
    is a small `#####`. Pick one heading size for the sidebar and use smaller, muted labels for
    sections.

## Avatars and brand

16. **The Flaticon avatars clash with the palette.** The pie is pink and magenta and the robot is
    pastel blue and lilac; neither colour is used anywhere else. A robot is also the most generic
    AI-assistant icon there is. Options:
    - A simple monogram "M" in Fraunces on crust brown for Mise, and the user's initials for the user.
    - Or no avatars at all: user messages right-aligned in a flour-coloured bubble, and Mise's replies
      as plain text on cream, as in modern chat apps.
17. **The page icon** is the pink pie as well. Use a brown "M" or a single-colour bread icon to match.

## Answer rendering (from the code)

18. **Citation markers stay in the text** as `[file_002 §Allergen information]`, which is internal
    IDs in the middle of a sentence. Render them as numbered superscripts (¹ ²) that match numbered
    source cards, and show the document title rather than `file_002`.
19. **Each source card has two columns**: title on the left, and a collection badge plus
    "score 0.83" on the right. The raw score is debug information for users; move it into a tooltip or
    a hover state.
20. **Artifact titles use the same small uppercase label as the login tagline.** Give charts and
    tables a real Fraunces heading.
21. **Each reply ends with "Sales · 4.2 s" in a grey caption.** That's fine, but pair it with copy and
    retry icons on hover instead of extra lines of text.

## Quick wins, in order of impact

1. Suggested-question chips on the empty state (#7 and #9).
2. One-click demo role cards on login (#4).
3. Replace the avatars and page icon (#16 and #17).
4. Rework the sidebar into an identity block and capability tags (#10–#13).
5. Citations as superscripts matched to numbered source cards (#18).
6. Narrower, borderless login with a picture (#1 and #2).
