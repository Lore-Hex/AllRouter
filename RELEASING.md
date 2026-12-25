# Releasing

1. CI on `main` is green.
2. Tag it:

   ```bash
   git tag -a v0.1.0 -m "v0.1.0"
   git push origin v0.1.0
   ```

GitHub Actions then tests, builds for macOS, Linux and Windows, and publishes the GitHub release with checksums. CI builds the same packages for every pull request, so a broken release setup shows up before the tag.

[BurstyRouter](https://github.com/Lore-Hex/BurstyRouter) is this program under another name. After a release here, update its `go.mod` and tag it too:

```bash
go get github.com/Lore-Hex/AllRouter@v0.1.0 && go mod tidy
```
