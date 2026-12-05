## Project Submission

Configure the access token provided for the submission platform once:

```sh
hwg-ml config init --token YOUR_TOKEN
```

The token is saved in your local CLI configuration. You can check the configured
server and whether a token is set with:

```sh
hwg-ml config show
```

Submit a project directory or a single file:

```sh
hwg-ml submit src data
```