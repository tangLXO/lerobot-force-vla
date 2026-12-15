"""Start the same FV04 entry point. Windows acquisition workers must not import policy/training libraries."""

if __name__ == "__main__":
    from fv04_approach import main

    main()
