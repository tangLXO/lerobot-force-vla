"""Run stationary Teacher supervision without importing PyTorch in X518 acquisition children."""


def main():
    import sys

    if sys.argv[1:2] == ["--01-a"]:
        sys.argv.pop(1)
        from fv01a_ui import main as start
    elif sys.argv[1:2] == ["--loopback"]:
        sys.argv.pop(1)
        from fv04_loopback import main as start
    else:
        from fv04_teacher_station import main as start
    start()


if __name__ == "__main__":
    main()
