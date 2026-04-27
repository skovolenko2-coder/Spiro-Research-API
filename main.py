# main.py — точка входа
import sys

def main():
    if len(sys.argv) > 1 and sys.argv[1] == "api":
        # API сервер
        import uvicorn
        print("\n  🌐 API: http://localhost:8000")
        print("  📖 Docs: http://localhost:8000/docs\n")
        uvicorn.run("api:app", host="0.0.0.0",
                    port=8000, reload=False, workers=1)
    else:
        # Обычный режим
        from unified_system import main as run
        run()

if __name__ == "__main__":
    main()