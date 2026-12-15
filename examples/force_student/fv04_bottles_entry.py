"""Skip the control and training imports in spawned sensor processes."""

if __name__ == "__main__":
    from fv04_bottles import main

    main()
